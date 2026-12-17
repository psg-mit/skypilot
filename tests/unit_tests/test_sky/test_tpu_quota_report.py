"""Tests for sky.policies.tpu_quota_report."""
# pylint: disable=redefined-outer-name
import hashlib
import json
import os
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from sky.policies import tpu_quota
from sky.policies import tpu_quota_report
from sky.utils import status_lib

_FILE = """\
unit: chips
pool:
  v4: 128
  v4-spot: 128
per_user:
  default: {v4: 32, v4-spot: 32}
  alice: {v4-spot: 64}
queued_resources:
  default: 50
  europe-west4-a: 200
per_user_queued_resources:
  default: {default: 12, europe-west4-a: 50}
  alice: {us-central2-b: 25}
reclaim_queued_resources: true
"""


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@pytest.fixture
def quota_path(tmp_path, monkeypatch):
    path = tmp_path / 'tpu_quota.yaml'
    monkeypatch.setenv(tpu_quota.QUOTA_FILE_ENV_VAR, str(path))
    return path


@pytest.fixture
def no_gcp(monkeypatch):
    """GCP quotas that load without calling GCP."""
    monkeypatch.setattr(tpu_quota_report, 'gcp_tpu_quotas', lambda: {
        'rows': [],
        'errors': []
    })


def _cluster(user, acc, use_spot, zone=None, queued=False, name='c'):
    handle = mock.MagicMock()
    handle.cluster_name_on_cloud = f'{name}-abcd'
    handle.launched_resources.accelerators = {acc: 1}
    handle.launched_resources.use_spot = use_spot
    handle.launched_resources.zone = zone
    handle.launched_resources.accelerator_args = ({
        'gcp_queued_resource': True
    } if queued else {})
    return {
        'name': name,
        'user_name': user,
        'status': status_lib.ClusterStatus.UP,
        'num_nodes': 1,
        'handle': handle,
    }


@pytest.mark.parametrize('content, message', [
    ('unit: [', 'not valid YAML'),
    ('- a\n- b\n', 'must be a mapping'),
    ('pool: {v4: 8}\nlimits: {}\n', 'Unknown keys'),
    ('pool: [v4]\n', '`pool` must be a mapping'),
    ('pool: {v4: 8}\nper_user: {bob: 4}\n', '`per_user.bob` must be'),
    ('unit: cores\n', 'unit must be'),
    ('pool: {v4: eight}\n', 'Invalid quota file'),
    ('pool: {v4: -1}\n', '`pool.v4` is negative'),
    ('pool: {v4: 8}\nper_user: {default: {v6e: 4}}\n', 'does not have'),
    ('pool: {v4: 8}\nper_user: {default: {v4: -4}}\n', 'is negative'),
    ('queued_resources: {default: -1}\n', 'is negative'),
    ('reclaim_queued_resources: yes please\n', 'must be true or false'),
    ('pool: {v4: 8}\ngcp: {v4: {api: gke, location: x}}\n',
     '`gcp.v4.api` must be'),
    ('per_user_queued_resources: {bob: 4}\n',
     '`per_user_queued_resources.bob` must be'),
    ('per_user_queued_resources: {default: {default: -1}}\n', 'is negative'),
    ('reclaim_queued_resources: yes please\n', 'true or false'),
])
def test_parse_quota_rejects(content, message):
    with pytest.raises(ValueError, match=message):
        tpu_quota_report.parse_quota(content)


def test_parse_quota_accepts_file():
    quota = tpu_quota_report.parse_quota(_FILE)
    assert quota.pool == {'v4': 128, 'v4-spot': 128}
    assert quota.queued_resources == {'default': 50, 'europe-west4-a': 200}
    assert tpu_quota_report.parse_quota('').pool == {}


def test_report_without_file(quota_path, no_gcp):
    report = tpu_quota_report.quota_report()
    assert report['path'] == str(quota_path)
    assert report['content'] is None
    assert report['sha256'] is None
    assert 'does not exist' in report['error']
    assert report['pool'] == []


def test_report_with_invalid_file(quota_path, no_gcp):
    quota_path.write_text('pool: {v4: -1}\n')
    report = tpu_quota_report.quota_report()
    assert 'is negative' in report['error']
    assert report['content'] == 'pool: {v4: -1}\n'


def test_report_usage_and_zones(quota_path, no_gcp, monkeypatch, tmp_path):
    quota_path.write_text(_FILE)
    clusters = [
        _cluster('alice', 'tpu-v4-8', True, 'us-central2-b', True, 'a'),
        _cluster('alice', 'tpu-v4-8', True, 'us-central2-b', True, 'b'),
        _cluster('bob', 'tpu-v4-8', False, 'us-central2-b', False, 'c'),
        _cluster('bob', 'tpu-v6e-8', True, 'us-east5-b', True, 'd'),
    ]
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: clusters)
    monkeypatch.setattr(tpu_quota, '_job_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])
    reclaims = tmp_path / 'reclaims.json'
    reclaims.write_text(
        json.dumps({
            'b': {
                'zone': 'us-central2-b',
                'user': 'alice',
                'for_user': 'carol',
                'count': 1,
                'started_at': time.time(),
            }
        }))
    monkeypatch.setattr(tpu_quota, 'RECLAIMS_FILE', str(reclaims))
    listed = {
        'us-central2-b': (50, {
            'a-abcd': ['ACTIVE'],
            'b-abcd': ['WAITING_FOR_RESOURCES']
        }),
        'us-east5-b': (3, {
            'd-abcd': ['ACTIVE']
        }),
        'europe-west4-a': (7, {}),
    }
    monkeypatch.setattr(tpu_quota, '_zone_queued_resources',
                        lambda zone: listed[zone])
    report = tpu_quota_report.quota_report()
    assert report['error'] is None
    assert report['sha256'] == _sha(_FILE)
    assert report['unit'] == 'chips'
    assert report['pool'] == [{
        'key': 'v4',
        'pool': 128,
        'used': 4,
        'default_share': 32,
        'users': {
            'bob': 4
        },
    }, {
        'key': 'v4-spot',
        'pool': 128,
        'used': 8,
        'default_share': 32,
        'users': {
            'alice': 8
        },
    }]
    # v6e is not governed, so it is not in any user's usage.
    assert report['usage_by_user'] == {
        'alice': {
            'v4-spot': 8
        },
        'bob': {
            'v4': 4
        },
    }
    assert report['per_user']['alice'] == {'v4-spot': 64}
    # The named zone and the zones of live queued-resource clusters; the
    # on-demand cluster without a queued resource adds no zone of its own.
    assert report['reclaim_queued_resources'] is True
    assert report['per_user_queued_resources']['alice'] == {'us-central2-b': 25}
    # Requests no live cluster owns count in `unowned`, against no user.
    assert report['queued_resources'] == [
        {
            'zone': 'europe-west4-a',
            'limit': 200,
            'default_user_limit': 50,
            'used': 7,
            'unowned': 7,
            'users': {},
            'reclaiming': {},
            'error': None
        },
        {
            'zone': 'us-central2-b',
            'limit': 50,
            'default_user_limit': 12,
            'used': 50,
            'unowned': 48,
            'users': {
                'alice': {
                    'used': 2,
                    'limit': 25
                }
            },
            'reclaiming': {
                'b': {
                    'user': 'alice',
                    'for_user': 'carol',
                    'count': 1
                }
            },
            'error': None
        },
        {
            'zone': 'us-east5-b',
            'limit': 50,
            'default_user_limit': 12,
            'used': 3,
            'unowned': 2,
            'users': {
                'bob': {
                    'used': 1,
                    'limit': 12
                }
            },
            'reclaiming': {},
            'error': None
        },
    ]


def test_report_leaves_out_finished_reclaims(quota_path, no_gcp, monkeypatch,
                                             tmp_path):
    quota_path.write_text('queued_resources: {us-central2-b: 50}\n')
    zone = 'us-central2-b'
    clusters = [
        _cluster('alice', 'tpu-v4-8', True, zone, True, name)
        for name in ('running', 'stuck')
    ]
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: clusters)
    monkeypatch.setattr(tpu_quota, '_job_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])
    monkeypatch.setattr(
        tpu_quota, '_zone_queued_resources', lambda zone: (2, {
            'running-abcd': ['WAITING_FOR_RESOURCES'],
            'stuck-abcd': ['ACTIVE'],
        }))
    now = time.time()
    started = {
        'running': now,
        'gone': now,
        'stuck': now - tpu_quota.RECLAIM_TIMEOUT_SECONDS - 60,
    }
    # `gone` holds no request any more; `stuck` still does, but the policy no
    # longer counts its reclaim.
    record = json.dumps({
        name: {
            'zone': zone,
            'user': 'alice',
            'for_user': 'carol',
            'count': 1,
            'started_at': started_at,
        } for name, started_at in started.items()
    })
    reclaims = tmp_path / 'reclaims.json'
    reclaims.write_text(record)
    monkeypatch.setattr(tpu_quota, 'RECLAIMS_FILE', str(reclaims))
    row, = tpu_quota_report.quota_report()['queued_resources']
    assert row['error'] is None
    assert row['reclaiming'] == {
        'running': {
            'user': 'alice',
            'for_user': 'carol',
            'count': 1
        }
    }
    # The policy prunes the record, under its admission lock; the report does
    # not write it.
    assert reclaims.read_text() == record


def test_report_lists_zones_where_gcp_sets_a_queue_limit(
        quota_path, monkeypatch):
    quota_path.write_text('queued_resources: {default: 50}\n')
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_job_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])
    monkeypatch.setattr(tpu_quota, '_zone_queued_resources', lambda zone:
                        (50, {}))

    def row(metric, scope, service='tpu.googleapis.com'):
        return {
            'service': service,
            'metric': metric,
            'display_name': metric,
            'scope': scope,
            'limit': 50,
            'default_limit': 50,
        }

    monkeypatch.setattr(
        tpu_quota_report, 'gcp_tpu_quotas', lambda: {
            'rows': [
                row('queuedResources', 'us-central2-b'),
                row('queuedResources', 'each zone'),
                row('tpu-v4s-pod', 'europe-west4-a'),
            ],
            'errors': [],
        })
    report = tpu_quota_report.quota_report()
    assert [r['zone'] for r in report['queued_resources']] == ['us-central2-b']
    assert report['queued_resources'][0]['limit'] == 50
    assert report['queued_resources'][0]['unowned'] == 50


def test_report_isolates_failures(quota_path, no_gcp, monkeypatch):
    quota_path.write_text(_FILE)
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])

    def jobs():
        raise RuntimeError('controller down')

    monkeypatch.setattr(tpu_quota, '_job_records', jobs)

    def zone_queued_resources(zone):
        raise RuntimeError(f'cannot list {zone}')

    monkeypatch.setattr(tpu_quota, '_zone_queued_resources',
                        zone_queued_resources)
    report = tpu_quota_report.quota_report()
    assert 'controller down' in report['usage_error']
    assert [row['used'] for row in report['pool']] == [None, None]
    assert [row['pool'] for row in report['pool']] == [128, 128]
    assert report['queued_resources'][0]['used'] is None
    assert 'cannot list europe-west4-a' in report['queued_resources'][0][
        'error']


def test_update_writes_file_and_keeps_backup(quota_path, no_gcp, monkeypatch):
    monkeypatch.setattr(tpu_quota_report, 'quota_report', lambda: 'report')
    quota_path.write_text('pool: {v4: 8}\n')
    os.chmod(quota_path, 0o664)
    result = tpu_quota_report.update_quota_file(_FILE, _sha('pool: {v4: 8}\n'))
    assert result == 'report'
    assert quota_path.read_text() == _FILE
    assert (quota_path.parent /
            'tpu_quota.yaml.bak').read_text() == 'pool: {v4: 8}\n'
    assert os.stat(quota_path).st_mode & 0o777 == 0o664
    assert not [
        p for p in quota_path.parent.iterdir()
        if p.name.startswith('.tpu_quota.')
    ]


def test_update_creates_missing_file(quota_path, monkeypatch):
    monkeypatch.setattr(tpu_quota_report, 'quota_report', lambda: 'report')
    tpu_quota_report.update_quota_file(_FILE)
    assert quota_path.read_text() == _FILE
    assert not (quota_path.parent / 'tpu_quota.yaml.bak').exists()


def test_update_refuses_stale_edit(quota_path, monkeypatch):
    monkeypatch.setattr(tpu_quota_report, 'quota_report', lambda: 'report')
    quota_path.write_text('pool: {v4: 16}\n')
    with pytest.raises(ValueError, match='changed since it was loaded'):
        tpu_quota_report.update_quota_file(_FILE, _sha('pool: {v4: 8}\n'))
    assert quota_path.read_text() == 'pool: {v4: 16}\n'


def test_update_refuses_invalid_file(quota_path, monkeypatch):
    monkeypatch.setattr(tpu_quota_report, 'quota_report', lambda: 'report')
    quota_path.write_text(_FILE)
    with pytest.raises(ValueError, match='is negative'):
        tpu_quota_report.update_quota_file('pool: {v4: -1}\n', _sha(_FILE))
    assert quota_path.read_text() == _FILE


def _metric(name, display, unit, buckets):
    return {
        'metric': name,
        'displayName': display,
        'consumerQuotaLimits': [{
            'unit': unit,
            'quotaBuckets': buckets
        }],
    }


def test_gcp_tpu_quotas_filters_and_isolates_errors(monkeypatch):
    metrics = {
        'compute.googleapis.com': [
            _metric('compute.googleapis.com/preemptible_tpu_podslice_v4',
                    'Preemptible TPU v4 PodSlice chips', '1/{project}/{region}',
                    [{
                        'effectiveLimit': '1024'
                    }]),
            # `output` holds the letters `tpu` but is not about TPUs.
            _metric('compute.googleapis.com/get_serial_port_output_requests',
                    'Instance GetSerialPortOutput requests', '1/min/{project}',
                    [{
                        'effectiveLimit': '4500'
                    }]),
        ],
        'tpu.googleapis.com': [
            _metric('tpu.googleapis.com/tpu-v4s-pod-preemptible',
                    'Preemptible TPU-V4 pod cores', '1/{project}/{zone}', [
                        {
                            'effectiveLimit': '256',
                            'dimensions': {
                                'zone': 'us-central2-b'
                            }
                        },
                        {},
                    ]),
            _metric('tpu.googleapis.com/queuedResources',
                    'Accepted QueuedResource requests', '1/{project}/{zone}', [{
                        'effectiveLimit': '50',
                        'defaultLimit': '50'
                    }]),
            _metric('tpu.googleapis.com/qps/create', 'Create requests',
                    '1/min/{project}', [{
                        'effectiveLimit': '91'
                    }]),
            _metric('tpu.googleapis.com/tpu-v5p', 'TPU-V5P cores',
                    '1/{project}/{region}', [{
                        'effectiveLimit': '-1'
                    }, {
                        'effectiveLimit': '0',
                        'dimensions': {
                            'region': 'us-east5'
                        }
                    }]),
        ],
    }

    def gcp_metrics(service):
        if service == 'compute.googleapis.com' and fail_compute:
            raise RuntimeError('permission denied')
        return metrics[service]

    fail_compute = False
    monkeypatch.setattr(tpu_quota_report, '_gcp_metrics', gcp_metrics)
    compute = tpu_quota_report.read_gcp_tpu_quotas()['rows']
    assert [
        r['metric'] for r in compute if r['service'] == 'compute.googleapis.com'
    ] == ['preemptible_tpu_podslice_v4']
    fail_compute = True
    result = tpu_quota_report.read_gcp_tpu_quotas()
    assert result['rows'] == [
        {
            'service': 'tpu.googleapis.com',
            'metric': 'queuedResources',
            'display_name': 'Accepted QueuedResource requests',
            'scope': 'each zone',
            'per': 'zone',
            'limit': 50,
            'default_limit': 50,
        },
        {
            'service': 'tpu.googleapis.com',
            'metric': 'tpu-v4s-pod-preemptible',
            'display_name': 'Preemptible TPU-V4 pod cores',
            'scope': 'us-central2-b',
            'per': 'zone',
            'limit': 256,
            'default_limit': None,
        },
        # A zero limit is kept: it forbids v5p through the TPU API there.
        {
            'service': 'tpu.googleapis.com',
            'metric': 'tpu-v5p',
            'display_name': 'TPU-V5P cores',
            'scope': 'us-east5',
            'per': 'region',
            'limit': 0,
            'default_limit': None,
        },
    ]
    assert result['errors'] == [
        'compute.googleapis.com: RuntimeError: permission denied'
    ]


def test_gcp_metrics_pages_through_service_usage(monkeypatch):
    pages = [{'metrics': [{'metric': 'a'}]}, {'metrics': [{'metric': 'b'}]}]
    requests = [mock.MagicMock(), mock.MagicMock()]
    for request, page in zip(requests, pages):
        request.execute.return_value = page
    metrics = mock.MagicMock()
    metrics.list.return_value = requests[0]
    metrics.list_next.side_effect = [requests[1], None]
    client = mock.MagicMock()
    client.services.return_value.consumerQuotaMetrics.return_value = metrics
    # pylint: disable=import-outside-toplevel
    from sky.adaptors import gcp
    from sky.clouds import gcp as gcp_cloud
    monkeypatch.setattr(gcp, 'build', lambda *a, **k: client)
    monkeypatch.setattr(gcp_cloud.GCP, 'get_project_id', lambda *a, **k: 'proj')
    assert tpu_quota_report._gcp_metrics(  # pylint: disable=protected-access
        'tpu.googleapis.com') == [{
            'metric': 'a'
        }, {
            'metric': 'b'
        }]
    metrics.list.assert_called_once_with(
        parent='projects/proj/services/tpu.googleapis.com', view='BASIC')


def test_report_checks_against_gcp(quota_path, monkeypatch):
    quota_path.write_text('''\
unit: chips
pool: {v4: 128, v4-spot: 512}
reclaim_queued_resources: true
gcp:
  v4: {api: tpu, location: us-central2-b}
''')
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_job_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])
    rows = [{
        'service': 'tpu.googleapis.com',
        'metric': metric,
        'display_name': metric,
        'scope': 'us-central2-b',
        'per': 'zone',
        'limit': 256,
        'default_limit': None,
    } for metric in ('tpu-v4s-pod', 'tpu-v4s-pod-preemptible')]
    monkeypatch.setattr(tpu_quota_report, 'gcp_tpu_quotas', lambda: {
        'rows': rows,
        'errors': []
    })
    report = tpu_quota_report.quota_report()
    assert report['error'] is None
    assert report['gcp_map'] == {
        'v4': {
            'api': 'tpu',
            'location': 'us-central2-b'
        }
    }
    assert report['checks']['pool']['v4']['status'] == 'ok'
    assert report['checks']['pool']['v4-spot']['status'] == 'over'
    assert report['checks']['alerts'] == [
        report['checks']['pool']['v4-spot']['message']
    ]
    assert [r['checked_for'] for r in report['gcp']['rows']] == [['v4'],
                                                                 ['v4-spot']]


def test_gcp_quotas_are_reused_until_they_expire(monkeypatch):
    reads = []

    def read():
        reads.append(1)
        return {'rows': [{'metric': 'm', 'checked_for': []}], 'errors': []}

    clock = [1000.0]
    monkeypatch.setattr(tpu_quota_report, '_gcp_cache', None)
    monkeypatch.setattr(tpu_quota_report, 'read_gcp_tpu_quotas', read)
    monkeypatch.setattr(tpu_quota_report.time, 'time', lambda: clock[0])
    first = tpu_quota_report.gcp_tpu_quotas()
    first['rows'][0]['checked_for'].append('v4')
    clock[0] += tpu_quota_report.GCP_CACHE_SECONDS - 1
    second = tpu_quota_report.gcp_tpu_quotas()
    assert len(reads) == 1
    assert second['fetched_at'] == 1000.0
    # A caller's marks do not reach the next caller.
    assert second['rows'][0]['checked_for'] == []
    clock[0] += 1
    tpu_quota_report.gcp_tpu_quotas()
    assert len(reads) == 2


def test_failed_gcp_read_is_not_reused(monkeypatch):
    reads = []

    def read():
        reads.append(1)
        return {'rows': [], 'errors': ['compute.googleapis.com: denied']}

    monkeypatch.setattr(tpu_quota_report, '_gcp_cache', None)
    monkeypatch.setattr(tpu_quota_report, 'read_gcp_tpu_quotas', read)
    tpu_quota_report.gcp_tpu_quotas()
    tpu_quota_report.gcp_tpu_quotas()
    assert len(reads) == 2


def test_gcp_error_keeps_status_and_message():
    error = RuntimeError('long details')
    error.resp = SimpleNamespace(status=403)
    error.reason = ('Permission denied to get quota on service '
                    '[tpu.googleapis.com]\nHelp Token: abc')
    assert tpu_quota_report._gcp_error(error) == (  # pylint: disable=protected-access
        'HTTP 403: Permission denied to get quota on service '
        '[tpu.googleapis.com] (the API server\'s identity needs '
        'serviceusage.quotas.get)')
    # An error without an HTTP status is shown as before.
    assert tpu_quota_report._gcp_error(  # pylint: disable=protected-access
        RuntimeError('boom')) == 'RuntimeError: boom'
