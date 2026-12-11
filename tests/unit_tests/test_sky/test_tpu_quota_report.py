"""Tests for sky.policies.tpu_quota_report."""
# pylint: disable=redefined-outer-name
import hashlib
import os
from unittest import mock

import pytest

from sky.policies import tpu_quota
from sky.policies import tpu_quota_reclaim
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
    reclaims.write_text('{"b": {"zone": "us-central2-b", "user": "alice", '
                        '"for_user": "carol", "count": 1, "started_at": 0}}')
    monkeypatch.setattr(tpu_quota_reclaim, 'RECLAIMS_FILE', str(reclaims))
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
        if service not in metrics:
            raise RuntimeError('permission denied')
        return metrics[service]

    monkeypatch.setattr(tpu_quota_report, '_gcp_metrics', gcp_metrics)
    result = tpu_quota_report.gcp_tpu_quotas()
    assert result['rows'] == [
        {
            'service': 'tpu.googleapis.com',
            'metric': 'queuedResources',
            'display_name': 'Accepted QueuedResource requests',
            'scope': 'each zone',
            'limit': 50,
            'default_limit': 50,
        },
        {
            'service': 'tpu.googleapis.com',
            'metric': 'tpu-v4s-pod-preemptible',
            'display_name': 'Preemptible TPU-V4 pod cores',
            'scope': 'us-central2-b',
            'limit': 256,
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
