"""Tests for sky.policies.tpu_quota."""
# pylint: disable=redefined-outer-name
import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest

import sky
from sky import admin_policy
from sky import exceptions
from sky import models
from sky import resources as resources_lib
from sky.backends import backend_utils
from sky.clouds.gcp import GCP
from sky.jobs import state as managed_job_state
from sky.jobs import utils as managed_job_utils
from sky.jobs.server import core as managed_jobs_core
from sky.policies import tpu_quota
from sky.server.requests import payloads
from sky.server.requests import request_names
from sky.server.requests import requests as api_requests
from sky.utils import admin_policy_utils
from sky.utils import common_utils
from sky.utils import config_utils
from sky.utils import locks
from sky.utils import status_lib

_LIMITS = {
    'unit': 'chips',
    'pool': {
        'v5p': 12,
        'v6e': 8
    },
    'per_user': {
        'default': {
            'v5p': 4
        },
        'alice': {
            'v5p': 8
        },
    },
}


def _cluster(user: str,
             accelerators: dict,
             num_nodes: int = 1,
             status=status_lib.ClusterStatus.UP,
             name: str = 'cluster') -> dict:
    handle = mock.MagicMock()
    handle.launched_resources.accelerators = accelerators
    return {
        'name': name,
        'user_name': user,
        'status': status,
        'num_nodes': num_nodes,
        'handle': handle,
    }


def _job(user: str,
         resources: str,
         status=managed_job_state.ManagedJobStatus.PENDING,
         name: str = 'job',
         pool: str = None,
         cluster_name: str = None) -> dict:
    return {
        'job_name': name,
        'user_name': user,
        'status': status,
        'resources': resources,
        'pool': pool,
        'current_cluster_name': cluster_name,
    }


def _request(user: str,
             accelerators,
             num_nodes: int = 1,
             request_name=request_names.AdminPolicyRequestName.CLUSTER_LAUNCH,
             at_client_side: bool = False,
             cluster_name=None,
             **resources_kwargs) -> admin_policy.UserRequest:
    if isinstance(accelerators, list):
        resources = [
            resources_lib.Resources(cloud=GCP(), accelerators=acc)
            for acc in accelerators
        ]
    else:
        resources = resources_lib.Resources(cloud=GCP(),
                                            accelerators=accelerators,
                                            **resources_kwargs)
    task = sky.Task(num_nodes=num_nodes).set_resources(resources)
    request_options = None
    if cluster_name is not None:
        request_options = admin_policy.RequestOptions(
            cluster_name=cluster_name,
            idle_minutes_to_autostop=None,
            down=False,
            dryrun=False)
    return admin_policy.UserRequest(task=task,
                                    skypilot_config=config_utils.Config(),
                                    request_name=request_name,
                                    request_options=request_options,
                                    at_client_side=at_client_side,
                                    user=models.User(id='h', name=user))


@pytest.fixture
def quota_file(tmp_path, monkeypatch):
    path = tmp_path / 'tpu_quota.yaml'
    monkeypatch.setenv(tpu_quota.QUOTA_FILE_ENV_VAR, str(path))

    def write(limits):
        import yaml  # pylint: disable=import-outside-toplevel
        path.write_text(yaml.safe_dump(limits))
        return path

    return write


class _FakeLock:
    """Records acquisitions; never blocks."""

    def __init__(self):
        self.held = False
        self.acquisitions = 0

    def __enter__(self):
        assert not self.held, 'the admission lock is not reentrant'
        self.held = True
        self.acquisitions += 1
        return self

    def __exit__(self, *exc):
        self.held = False


@pytest.fixture
def usage(monkeypatch):
    """Sets the clusters, jobs and requests the policy sees.

    ``admitted`` collects the reservations the policy records, each tagged
    with whether the admission lock was held at the time.
    """
    state = {
        'clusters': [],
        'jobs': [],
        'parked': [],
        'running': [],
        'admitted': [],
        # zone -> (queued resources listed by GCP,
        #          {owning cluster on cloud: its requests' states})
        'queued': {},
        'lock': _FakeLock(),
    }
    monkeypatch.setattr(tpu_quota, '_cluster_records',
                        lambda: state['clusters'])
    monkeypatch.setattr(tpu_quota, '_job_records', lambda: state['jobs'])
    monkeypatch.setattr(tpu_quota, '_parked_requests', lambda: state['parked'])
    monkeypatch.setattr(tpu_quota, '_running_requests',
                        lambda: state['running'])
    monkeypatch.setattr(tpu_quota, '_admission_lock', lambda: state['lock'])
    # Clusters with an active launch request: by default every cluster.
    state['launching'] = None
    monkeypatch.setattr(
        tpu_quota, '_active_launch_clusters',
        lambda: set(str(c.get('name')) for c in state['clusters'])
        if state['launching'] is None else state['launching'])

    def zone_queued_resources(zone):
        value = state['queued'].get(zone, (0, {}))
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(tpu_quota, '_zone_queued_resources',
                        zone_queued_resources)

    def record(user, unit, demand, cluster_name, job_name, queued=None):
        entry = {
            'user': user,
            'unit': unit,
            'demand': demand,
            'cluster': cluster_name,
            'job': job_name,
            'locked': state['lock'].held,
        }
        if queued is not None:
            entry['queued'] = queued
        state['admitted'].append(entry)

    monkeypatch.setattr(tpu_quota, '_record_admission', record)
    return state


def _parked(user_id: str, status_msg: str):
    request = mock.MagicMock()
    request.request_id = f'req-{user_id}-{len(status_msg)}'
    request.user_id = user_id
    request.status_msg = status_msg
    return request


def _running(request_id: str,
             user: str = None,
             demand: dict = None,
             cluster: str = None,
             job: str = None,
             unit: str = 'chips',
             status_msg: str = None):
    """A RUNNING launch request, admitted unless ``status_msg`` is given."""
    request = mock.MagicMock()
    request.request_id = request_id
    if status_msg is None:
        reservation = {
            'user': user,
            'unit': unit,
            'demand': demand,
            'cluster': cluster,
            'job': job,
        }
        status_msg = f'[tpu-quota admitted] {json.dumps(reservation)}'
    request.status_msg = status_msg
    return request


@pytest.mark.parametrize('acc_name, family, chips', [
    ('tpu-v5p-8', 'v5p', 4),
    ('tpu-v5p-16', 'v5p', 8),
    ('tpu-v4-8', 'v4', 4),
    ('tpu-v2-8', 'v2', 4),
    ('tpu-v5litepod-4', 'v5litepod', 4),
    ('tpu-v6e-1', 'v6e', 1),
    ('tpu-v6e-8', 'v6e', 8),
])
def test_family_and_chips(acc_name, family, chips):
    assert tpu_quota.tpu_family(acc_name) == family
    assert tpu_quota.tpu_amount(acc_name, 'chips') == chips
    assert tpu_quota.tpu_amount(acc_name, 'slices') == 1


def test_family_of_non_tpu_is_none():
    assert tpu_quota.tpu_family('H100') is None
    assert tpu_quota.tpu_family('tpu-v5-lite-podslice') is None


def test_quota_user_limit_fallbacks():
    quota = tpu_quota.Quota.from_dict(_LIMITS)
    assert quota.user_limit('alice', 'v5p') == 8
    assert quota.user_limit('bob', 'v5p') == 4
    # Not in the user's limits nor in default: the pool is the limit.
    assert quota.user_limit('alice', 'v6e') == 8


def test_quota_rejects_unknown_unit():
    with pytest.raises(ValueError, match='unit'):
        tpu_quota.Quota.from_dict({'unit': 'cores', 'pool': {}})


def test_load_quota_fails_open(quota_file):
    assert tpu_quota.load_quota() is None  # missing file
    path = quota_file(_LIMITS)
    assert tpu_quota.load_quota().pool == {'v5p': 12, 'v6e': 8}
    path.write_text('unit: [')
    assert tpu_quota.load_quota() is None  # malformed file


def test_task_demand_of_compute_slice():
    # A 2-host v5p slice of the Compute Engine API: tpu-v5p-8 on each host.
    task = sky.Task(num_nodes=2).set_resources(
        resources_lib.Resources(cloud=GCP(),
                                accelerators='tpu-v5p-8',
                                accelerator_args={
                                    'api': 'compute',
                                    'topology': '2x2x2'
                                }))
    assert tpu_quota.task_demand(task, 'chips') == {'v5p': 8}
    assert tpu_quota.task_demand(task, 'slices') == {'v5p': 2}


def test_task_demand_counts_nodes_and_largest_candidate():
    req = _request('bob', 'tpu-v5p-8', num_nodes=2)
    assert tpu_quota.task_demand(req.task, 'chips') == {'v5p': 8}
    req = _request('bob', ['tpu-v5p-8', 'tpu-v5p-16', 'tpu-v6e-4'])
    assert tpu_quota.task_demand(req.task, 'chips') == {'v5p': 8, 'v6e': 4}
    req = _request('bob', {'H100': 8})
    assert not tpu_quota.task_demand(req.task, 'chips')


def test_current_usage_from_clusters_and_jobs(usage):
    usage['clusters'] = [
        _cluster('alice', {'tpu-v5p-8': 1}, num_nodes=2),
        _cluster('bob', {'tpu-v6e-4': 1}),
        _cluster('bob', {'tpu-v5p-8': 1},
                 status=status_lib.ClusterStatus.STOPPED),
        _cluster('carol', {'H100': 8}),
        # The Compute Engine API path records the same accelerator name.
        _cluster('carol', {'tpu-v5p-8': 1}),
    ]
    usage['jobs'] = [
        _job('bob', '1x[tpu-v5p-8:1][Spot]'),
        _job('bob',
             '2x[tpu-v6e-1:1]',
             status=managed_job_state.ManagedJobStatus.RUNNING),
        _job('alice',
             '1x[tpu-v5p-8:1]',
             status=managed_job_state.ManagedJobStatus.SUCCEEDED),
        _job('alice', '1x[CPU:2+]'),
    ]
    by_user, total = tpu_quota.current_usage('chips')
    assert by_user == {
        'alice': {
            'v5p': 8
        },
        'bob': {
            'v6e': 6,
            'v5p-spot': 4
        },
        'carol': {
            'v5p': 4
        },
    }
    assert total == {'v5p': 12, 'v5p-spot': 4, 'v6e': 6}


def test_current_usage_reads_accelerators_string(usage):
    usage['clusters'] = [{
        'user_name': 'bob',
        'status': status_lib.ClusterStatus.UP,
        'num_nodes': 1,
        'accelerators': '{\'tpu-v6e-4\': 1}',
    }]
    assert tpu_quota.current_usage('chips')[1] == {'v6e': 4}


def _apply(req):
    return tpu_quota.TPUQuotaPolicy.validate_and_mutate(req)


def test_admits_within_share(quota_file, usage):
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1})]
    result = _apply(_request('alice', 'tpu-v5p-8', cluster_name='c2'))
    assert result.task is not None
    # The admission is recorded under the lock, keyed by the cluster name.
    assert usage['admitted'] == [{
        'user': 'alice',
        'unit': 'chips',
        'demand': {
            'v5p': 4
        },
        'cluster': 'c2',
        'job': None,
        'locked': True,
    }]
    assert usage['lock'].acquisitions == 1


def test_admits_borrowing_while_pool_has_room(quota_file, usage):
    quota_file(_LIMITS)
    # bob is at his share of 4; the pool (12) has 8 left.
    usage['clusters'] = [_cluster('bob', {'tpu-v5p-8': 1})]
    _apply(_request('bob', 'tpu-v5p-8'))


def test_parks_when_over_share_and_pool_full(quota_file, usage):
    quota_file(_LIMITS)
    usage['clusters'] = [
        _cluster('alice', {'tpu-v5p-8': 1}, num_nodes=2),
        _cluster('bob', {'tpu-v5p-8': 1}),
    ]
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('bob', 'tpu-v5p-8'))
    assert exc_info.value.retry_wait_seconds == tpu_quota.RETRY_WAIT_SECONDS
    message = str(exc_info.value)
    assert message.startswith('[tpu-quota v5p over-share]')
    assert 'bob is at 4/4 v5p chips' in message
    # The pool is a hard cap: carol is within her share (0 of 4) but the pool
    # has no room, so she is parked too, with a marker that says she is
    # within her share.
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('carol', 'tpu-v5p-8'))
    assert str(exc_info.value).startswith('[tpu-quota v5p under-share]')


def test_within_share_but_pool_full_parks(quota_file, usage):
    quota_file({'unit': 'chips', 'pool': {'v5p': 4}, 'per_user': {}})
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1})]
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_request('bob', 'tpu-v5p-8'))


def test_borrower_yields_to_parked_user_within_share(quota_file, usage):
    quota_file(_LIMITS)
    # bob is at his share; the pool has room, but carol is parked within
    # her share for the same family, so bob yields.
    usage['clusters'] = [_cluster('bob', {'tpu-v5p-8': 1})]
    usage['parked'] = [
        _parked(
            'carol-id', '[tpu-quota v5p under-share] carol is at 0/4 '
            'v5p chips and the pool is full (12/12). (waiting to resume)'),
    ]
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('bob', 'tpu-v5p-8'))
    assert 'Yielding' in str(exc_info.value)
    # A parked request of another family, of another borrower, or of bob
    # himself does not make bob yield.
    usage['parked'] = [
        _parked('carol-id', '[tpu-quota v6e under-share] ...'),
        _parked('dave-id', '[tpu-quota v5p over-share] ...'),
        _parked('h', '[tpu-quota v5p under-share] ...'),
        _parked('erin-id', 'Waiting for the cluster lock (retrying in 10s)'),
    ]
    _apply(_request('bob', 'tpu-v5p-8'))
    # A user within their share never yields.
    usage['parked'] = [_parked('carol-id', '[tpu-quota v5p under-share] ...')]
    _apply(_request('alice', 'tpu-v5p-8'))


def test_under_share_waiters_parses_markers(usage):
    usage['parked'] = [
        _parked('a', '[tpu-quota v5p under-share] x'),
        _parked('b', '[tpu-quota v5p over-share] x'),
        _parked('c', 'no marker'),
        _parked('me', '[tpu-quota v5p under-share] x'),
    ]
    assert tpu_quota.under_share_waiters('v5p', 'me') == ['req-a-29']
    assert not tpu_quota.under_share_waiters('v6e', 'me')


def _parked_launch(cluster_name, status_msg):
    request = _parked(cluster_name, status_msg)
    request.cluster_name = cluster_name
    return request


def test_quota_holds_reads_marked_launches(usage):
    usage['parked'] = [
        _parked_launch(
            'w-1', '[tpu-quota queued:us-central2-b over-share] '
            '[tpu-quota queued-resources] ellieyhc waits for 1 '
            'queued-resource request(s): us-central2-b: ellieyhc at 14/12, '
            'zone at 50/50. (retrying in 60s)'),
        _parked_launch(
            'w-2', '[tpu-quota v5p under-share] alice is at 0/96 v5p chips '
            'and the pool is full (384/384). Waiting for 4 chips to free '
            'up. (waiting to resume)'),
        _parked_launch(
            'w-3', 'Waiting for the TPU quota admission lock. '
            '(retrying in 60s)'),
        _parked_launch(None, '[tpu-quota v5p over-share] x'),
    ]
    assert tpu_quota.quota_holds() == {
        'w-1': 'ellieyhc waits for 1 queued-resource request(s): '
               'us-central2-b: ellieyhc at 14/12, zone at 50/50.',
        'w-2': 'alice is at 0/96 v5p chips and the pool is full (384/384). '
               'Waiting for 4 chips to free up.',
    }


@pytest.mark.usefixtures('usage')
def test_rejects_request_larger_than_pool(quota_file):
    quota_file(_LIMITS)
    with pytest.raises(ValueError, match='never be admitted'):
        _apply(_request('alice', 'tpu-v5p-32'))


def test_ungoverned_requests_pass(quota_file, usage):
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=3)]
    _apply(_request('alice', {'H100': 8}))
    _apply(_request('alice', 'tpu-v5litepod-8'))  # family not in pool
    _apply(_request('alice', 'tpu-v5p-8', at_client_side=True))
    _apply(
        _request(
            'alice',
            'tpu-v5p-8',
            request_name=request_names.AdminPolicyRequestName.CLUSTER_EXEC))


def test_missing_quota_file_admits(usage):
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=10)]
    _apply(_request('alice', 'tpu-v5p-8'))


def test_jobs_launch_is_gated(quota_file, usage):
    quota_file(_LIMITS)
    usage['jobs'] = [
        _job('alice',
             '3x[tpu-v5p-8:1]',
             status=managed_job_state.ManagedJobStatus.RUNNING)
    ]
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(
            _request(
                'bob',
                'tpu-v5p-8',
                request_name=request_names.AdminPolicyRequestName.JOBS_LAUNCH))


@pytest.fixture
def pool_job_receipt(monkeypatch):
    receipt = SimpleNamespace(name='sky.jobs.launch',
                              user_id='h',
                              request_body=payloads.JobsLaunchBody(
                                  task='',
                                  name='train',
                                  pool='existing-pool',
                                  env_vars={}))
    monkeypatch.setattr(common_utils, 'is_in_request_context', lambda: True)
    monkeypatch.setattr(common_utils, 'get_current_request_id',
                        lambda: 'req-me')
    monkeypatch.setattr(api_requests, 'get_request', lambda _: receipt)
    return receipt


def test_pool_job_reuses_capacity_even_when_pool_is_over_quota(
        quota_file, usage, pool_job_receipt):
    del pool_job_receipt
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=10)]
    _apply(
        _request('bob',
                 'tpu-v5p-8',
                 request_name=request_names.AdminPolicyRequestName.JOBS_LAUNCH))
    assert usage['admitted'] == []
    assert usage['lock'].acquisitions == 0
    # The physical pool's next worker still needs quota.
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(
            _request('bob',
                     'tpu-v5p-8',
                     request_name=request_names.AdminPolicyRequestName.
                     SERVE_LAUNCH_REPLICA))


@pytest.mark.parametrize('mismatch', [
    'missing_context',
    'missing_receipt',
    'wrong_request',
    'wrong_owner',
    'wrong_body',
    'no_pool',
    'empty_pool',
])
def test_pool_job_exemption_requires_exact_server_receipt(
        quota_file, usage, pool_job_receipt, monkeypatch, mismatch):
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=3)]
    if mismatch == 'missing_context':
        monkeypatch.setattr(common_utils, 'is_in_request_context',
                            lambda: False)
    elif mismatch == 'missing_receipt':
        monkeypatch.setattr(api_requests, 'get_request', lambda _: None)
    elif mismatch == 'wrong_request':
        pool_job_receipt.name = 'sky.launch'
    elif mismatch == 'wrong_owner':
        pool_job_receipt.user_id = 'someone-else'
    elif mismatch == 'wrong_body':
        pool_job_receipt.request_body = SimpleNamespace(pool='existing-pool')
    elif mismatch == 'no_pool':
        pool_job_receipt.request_body.pool = None
    else:
        pool_job_receipt.request_body.pool = ''
    request = _request(
        'bob',
        'tpu-v5p-8',
        request_name=request_names.AdminPolicyRequestName.JOBS_LAUNCH)
    request.task.metadata.update({'pool': 'existing-pool'})
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(request)
    assert usage['admitted'] == []


def test_pool_job_exemption_does_not_apply_to_cluster_launch(
        quota_file, usage, pool_job_receipt):
    del pool_job_receipt
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=3)]
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_request('bob', 'tpu-v5p-8'))


def test_paused_error_propagates_through_admin_policy_utils(
        quota_file, usage, monkeypatch):
    quota_file(_LIMITS)
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, num_nodes=3)]
    config = config_utils.Config.from_dict(
        {'admin_policy': 'sky.policies.tpu_quota.TPUQuotaPolicy'})
    monkeypatch.setattr(sky.skypilot_config, '_get_loaded_config',
                        lambda *a, **k: config)
    monkeypatch.setattr(admin_policy_utils.common_utils, 'get_current_user',
                        lambda: models.User(id='h', name='bob'))
    task = sky.Task().set_resources(
        resources_lib.Resources(cloud=GCP(), accelerators='tpu-v5p-8'))
    with pytest.raises(exceptions.ExecutionPausedError):
        admin_policy_utils.apply(
            task, request_names.AdminPolicyRequestName.CLUSTER_LAUNCH)
    # Other policy failures are still wrapped as rejections.
    task = sky.Task().set_resources(
        resources_lib.Resources(cloud=GCP(), accelerators='tpu-v5p-32'))
    with pytest.raises(exceptions.UserRequestRejectedByPolicy):
        admin_policy_utils.apply(
            task, request_names.AdminPolicyRequestName.CLUSTER_LAUNCH)


def test_parked_request_records_no_admission(quota_file, usage):
    quota_file({'unit': 'chips', 'pool': {'v5p': 4}, 'per_user': {}})
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1})]
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_request('bob', 'tpu-v5p-8'))
    assert usage['admitted'] == []
    assert usage['lock'].acquisitions == 1
    assert not usage['lock'].held


def test_passthrough_skips_the_lock(quota_file, usage):
    quota_file(_LIMITS)
    _apply(_request('alice', {'H100': 8}))
    _apply(_request('alice', 'tpu-v5p-8', at_client_side=True))
    assert usage['lock'].acquisitions == 0


@pytest.mark.usefixtures('usage')
def test_lock_timeout_parks_without_family_marker(quota_file, monkeypatch):
    quota_file(_LIMITS)

    @contextlib.contextmanager
    def timeout():
        raise locks.LockTimeout('busy')
        yield  # pylint: disable=unreachable

    monkeypatch.setattr(tpu_quota, '_admission_lock', timeout)
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('alice', 'tpu-v5p-8'))
    assert 'admission lock' in str(exc_info.value)
    # No family marker, so borrowers do not yield to this request.
    assert '-share]' not in str(exc_info.value)


def test_admitted_but_invisible_request_counts_as_usage(quota_file, usage):
    """Two requests admitted back to back cannot jointly exceed the pool."""
    quota_file({'unit': 'chips', 'pool': {'v5p': 8}, 'per_user': {}})
    # alice's request was admitted a moment ago; her cluster is not in the
    # cluster table yet.
    usage['running'] = [
        _running('req-a', user='alice', demand={'v5p': 8}, cluster='a')
    ]
    assert tpu_quota.current_usage('chips') == ({
        'alice': {
            'v5p': 8
        }
    }, {
        'v5p': 8
    })
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('bob', 'tpu-v5p-8'))
    assert 'pool is full (8/8)' in str(exc_info.value)


def test_reservation_dropped_once_cluster_is_visible(quota_file, usage):
    quota_file({'unit': 'chips', 'pool': {'v5p': 8}, 'per_user': {}})
    usage['running'] = [
        _running('req-a', user='alice', demand={'v5p': 4}, cluster='a')
    ]
    usage['clusters'] = [
        _cluster('alice', {'tpu-v5p-8': 1},
                 status=status_lib.ClusterStatus.INIT,
                 name='a')
    ]
    # 4 from the cluster record only, so bob's 4 fit.
    assert tpu_quota.current_usage('chips')[1] == {'v5p': 4}
    _apply(_request('bob', 'tpu-v5p-8'))


def test_reservation_dropped_once_job_is_visible(usage):
    usage['running'] = [
        _running('req-a', user='alice', demand={'v6e': 8}, job='train'),
        _running('req-b', user='alice', demand={'v6e': 8}, job='eval'),
    ]
    usage['jobs'] = [_job('alice', '1x[tpu-v6e-8:1]', name='train')]
    assert tpu_quota.current_usage('chips')[1] == {'v6e': 16}


def test_pending_reservations_skip_self_and_unadmitted(usage, monkeypatch):
    monkeypatch.setattr(common_utils, 'get_current_request_id',
                        lambda: 'req-me')
    usage['running'] = [
        _running('req-me', user='alice', demand={'v5p': 4}),
        # Running but still waiting for the admission lock: nothing recorded.
        _running('req-b', status_msg=''),
        _running('req-c', status_msg='[tpu-quota admitted] not json'),
        _running('req-d', user='bob', demand={'v5p': 4}, unit='slices'),
        _running('req-e', user='carol', demand={'v5p': 4}),
    ]
    assert [r['user'] for r in tpu_quota.pending_reservations(set(), set())
           ] == ['bob', 'carol']
    # The slices reservation does not mix with a chips quota.
    assert tpu_quota.current_usage('chips') == ({
        'carol': {
            'v5p': 4
        }
    }, {
        'v5p': 4
    })


def test_record_admission_writes_marker(monkeypatch):
    request = mock.MagicMock()
    request.status_msg = None

    @contextlib.contextmanager
    def update_request(request_id):
        assert request_id == 'req-me'
        yield request

    monkeypatch.setattr(common_utils, 'is_in_request_context', lambda: True)
    monkeypatch.setattr(common_utils, 'get_current_request_id',
                        lambda: 'req-me')
    monkeypatch.setattr(api_requests, 'update_request', update_request)
    tpu_quota._record_admission(  # pylint: disable=protected-access
        'alice', 'chips', {'v5p': 4}, 'c', None)
    marker = '[tpu-quota admitted] '
    assert request.status_msg.startswith(marker)
    assert json.loads(request.status_msg[len(marker):]) == {
        'user': 'alice',
        'unit': 'chips',
        'demand': {
            'v5p': 4
        },
        'cluster': 'c',
        'job': None,
    }


def test_record_admission_outside_request_context_is_noop(monkeypatch):
    monkeypatch.setattr(common_utils, 'is_in_request_context', lambda: False)
    monkeypatch.setattr(api_requests, 'update_request',
                        mock.MagicMock(side_effect=AssertionError))
    tpu_quota._record_admission(  # pylint: disable=protected-access
        'alice', 'chips', {'v5p': 4}, None, None)


def test_cluster_records_include_controller_launched_clusters(monkeypatch):
    calls = []
    monkeypatch.setattr(backend_utils, 'get_clusters',
                        lambda **kwargs: calls.append(kwargs) or [])
    records = tpu_quota._cluster_records()  # pylint: disable=protected-access
    assert not records
    assert calls[0]['all_users'] is True
    assert calls[0]['_include_is_managed'] is True


def test_job_on_pool_is_not_counted(usage):
    # The pool's workers hold the TPUs and are counted as clusters.
    usage['clusters'] = [
        _cluster('alice', {'tpu-v5p-8': 1}, name='pool-1'),
        _cluster('alice', {'tpu-v5p-8': 1}, name='pool-2'),
    ]
    usage['jobs'] = [
        _job('alice',
             '1x[tpu-v5p-8:1]',
             status=managed_job_state.ManagedJobStatus.RUNNING,
             pool='pool',
             cluster_name='pool-1'),
        _job('alice', '1x[tpu-v5p-8:1]', pool='pool'),
    ]
    assert tpu_quota.current_usage('chips')[1] == {'v5p': 8}


def test_job_with_visible_cluster_is_counted_once(usage):
    usage['clusters'] = [
        _cluster('bob', {'tpu-v6e-8': 1},
                 status=status_lib.ClusterStatus.INIT,
                 name='train-7')
    ]
    usage['jobs'] = [
        _job('bob',
             '1x[tpu-v6e-8:1]',
             status=managed_job_state.ManagedJobStatus.STARTING,
             cluster_name='train-7'),
        # Still waiting in the controller's queue: no cluster yet.
        _job('bob', '1x[tpu-v6e-8:1]', cluster_name=None),
    ]
    assert tpu_quota.current_usage('chips')[1] == {'v6e': 16}


def test_pool_worker_launch_is_gated(quota_file, usage):
    quota_file({'unit': 'chips', 'pool': {'v5p': 8}, 'per_user': {}})
    usage['clusters'] = [_cluster('alice', {'tpu-v5p-8': 1}, name='pool-1')]
    replica = request_names.AdminPolicyRequestName.SERVE_LAUNCH_REPLICA
    _apply(
        _request('alice',
                 'tpu-v5p-8',
                 request_name=replica,
                 cluster_name='pool-2'))
    assert usage['admitted'][0]['cluster'] == 'pool-2'
    usage['clusters'].append(_cluster('alice', {'tpu-v5p-8': 1}, name='pool-2'))
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(
            _request('alice',
                     'tpu-v5p-8',
                     request_name=replica,
                     cluster_name='pool-3'))


@pytest.mark.parametrize('request_name', [
    request_names.AdminPolicyRequestName.SERVE_UP,
    request_names.AdminPolicyRequestName.SERVE_UPDATE,
])
def test_pool_definition_checks_worker_size_only(quota_file, usage,
                                                 request_name):
    quota_file({'unit': 'chips', 'pool': {'v5p': 8}, 'per_user': {}})
    usage['clusters'] = [
        _cluster('alice', {'tpu-v5p-8': 1}, num_nodes=2, name='pool-1')
    ]
    # The pool is full, but defining a pool takes no quota: its workers are
    # gated when they launch.
    _apply(_request('alice', 'tpu-v5p-8', request_name=request_name))
    assert usage['lock'].acquisitions == 0
    assert usage['admitted'] == []
    with pytest.raises(ValueError, match='worker needs 16 v5p chips'):
        _apply(_request('alice', 'tpu-v5p-32', request_name=request_name))


def test_job_records_without_jobs_controller_is_empty(monkeypatch):
    monkeypatch.setattr(
        managed_jobs_core, 'queue_v2',
        mock.MagicMock(side_effect=exceptions.ClusterNotUpError(
            'No in-progress managed jobs.')))
    assert not tpu_quota._job_records()  # pylint: disable=protected-access


def test_job_records_request_owner_and_cluster(monkeypatch):
    job = {'job_id': 4198, 'user_name': 'bob'}
    queue_v2 = mock.MagicMock(return_value=([job], 1, {}, 1, []))
    monkeypatch.setattr(managed_jobs_core, 'queue_v2', queue_v2)
    assert tpu_quota._job_records() == [job]  # pylint: disable=protected-access
    kwargs = queue_v2.call_args.kwargs
    assert (kwargs['skip_finished'], kwargs['all_users']) == (True, True)
    assert {
        'user_name', 'current_cluster_name', 'task_name', 'job_id', 'resources',
        'status', 'pool'
    } <= set(kwargs['fields'])


def test_job_cluster_named_from_task_is_counted_once(usage):
    # The jobs controller leaves `current_cluster_name` empty for a job that
    # is not on a pool; its cluster is named from the task name and job id.
    cluster = managed_job_utils.generate_managed_job_cluster_name(
        'harvest', 4198)
    usage['clusters'] = [
        _cluster('bob', {'tpu-v5p-8': 1}, name=cluster),
    ]
    usage['clusters'][0]['handle'].launched_resources.use_spot = True
    running = _job('bob',
                   '1x[tpu-v5p-8:1][Spot]',
                   status=managed_job_state.ManagedJobStatus.RUNNING,
                   name='harvest')
    running.update({'task_name': 'harvest', 'job_id': 4198})
    pending = _job('bob', '1x[tpu-v5p-8:1][Spot]', name='train')
    pending.update({'task_name': 'train', 'job_id': 4202})
    usage['jobs'] = [running, pending]
    by_user, total = tpu_quota.current_usage('chips')
    assert by_user == {'bob': {'v5p-spot': 8}}
    assert total == {'v5p-spot': 8}


def test_job_records_failure_parks(monkeypatch):
    monkeypatch.setattr(managed_jobs_core, 'queue_v2',
                        mock.MagicMock(side_effect=RuntimeError('ssh failed')))
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='Failed to read the managed jobs'):
        tpu_quota._job_records()  # pylint: disable=protected-access


def test_job_records_failure_parks_through_admin_policy_utils(
        quota_file, monkeypatch):
    quota_file(_LIMITS)
    monkeypatch.setattr(tpu_quota, '_cluster_records', lambda: [])
    monkeypatch.setattr(tpu_quota, '_running_requests', lambda: [])
    monkeypatch.setattr(tpu_quota, '_parked_requests', lambda: [])
    monkeypatch.setattr(
        managed_jobs_core, 'queue_v2',
        mock.MagicMock(side_effect=exceptions.ClusterNotUpError('none')))
    config = config_utils.Config.from_dict(
        {'admin_policy': 'sky.policies.tpu_quota.TPUQuotaPolicy'})
    monkeypatch.setattr(sky.skypilot_config, '_get_loaded_config',
                        lambda *a, **k: config)
    monkeypatch.setattr(admin_policy_utils.common_utils, 'get_current_user',
                        lambda: models.User(id='h', name='bob'))
    monkeypatch.setattr(tpu_quota.locks, 'get_lock',
                        lambda *a, **k: contextlib.nullcontext())
    task = sky.Task().set_resources(
        resources_lib.Resources(cloud=GCP(), accelerators='tpu-v5p-8'))
    # No jobs controller: the launch is admitted, not rejected.
    admin_policy_utils.apply(
        task, request_names.AdminPolicyRequestName.CLUSTER_LAUNCH)


_SPLIT_LIMITS = {
    'unit': 'chips',
    'pool': {
        'v4': 8,
        'v4-spot': 12,
        'v5p': 8,
    },
    'per_user': {
        'default': {
            'v4': 4,
            'v4-spot': 4,
        },
    },
}


def test_quota_folds_spot_into_family_without_spot_key():
    quota = tpu_quota.Quota.from_dict(_SPLIT_LIMITS)
    assert quota.governing_key('v4') == 'v4'
    assert quota.governing_key('v4-spot') == 'v4-spot'
    # No v5p-spot key: spot v5p counts against v5p.
    assert quota.governing_key('v5p-spot') == 'v5p'
    assert quota.governing_key('v6e') is None
    assert quota.governing_key('v6e-spot') is None
    assert quota.fold({
        'v4': 4,
        'v4-spot': 8,
        'v5p': 4,
        'v5p-spot': 4,
        'v6e-spot': 8,
    }) == {
        'v4': 4,
        'v4-spot': 8,
        'v5p': 8,
    }
    assert quota.user_limit('bob', 'v4-spot') == 4


def test_task_demand_keys_spot_separately():
    task = sky.Task().set_resources(
        resources_lib.Resources(cloud=GCP(),
                                accelerators='tpu-v4-8',
                                use_spot=True))
    assert tpu_quota.task_demand(task, 'chips') == {'v4-spot': 4}
    task = sky.Task().set_resources(
        resources_lib.Resources(cloud=GCP(), accelerators='tpu-v4-8'))
    assert tpu_quota.task_demand(task, 'chips') == {'v4': 4}


def test_current_usage_keys_spot_clusters_and_jobs(usage):
    spot = _cluster('alice', {'tpu-v4-8': 1}, name='spot')
    spot['handle'].launched_resources.use_spot = True
    usage['clusters'] = [
        spot,
        _cluster('alice', {'tpu-v4-8': 1}, name='on-demand'),
        # A record without a handle names spot in its resources string.
        {
            'name': 'bare',
            'user_name': 'bob',
            'status': status_lib.ClusterStatus.UP,
            'num_nodes': 1,
            'accelerators': '{\'tpu-v4-8\': 1}',
            'resources_str': '1x GCP([Spot], {\'tpu-v4-8\': 1})',
        },
    ]
    usage['jobs'] = [_job('bob', '1x[tpu-v4-8:1][Spot]')]
    by_user, total = tpu_quota.current_usage('chips')
    assert by_user == {
        'alice': {
            'v4-spot': 4,
            'v4': 4
        },
        'bob': {
            'v4-spot': 8
        },
    }
    assert total == {'v4-spot': 12, 'v4': 4}


def _v4_cluster(user: str, use_spot: bool, name: str) -> dict:
    record = _cluster(user, {'tpu-v4-8': 1}, name=name)
    record['handle'].launched_resources.use_spot = use_spot
    return record


def test_spot_and_on_demand_pools_are_separate(quota_file, usage):
    quota_file(_SPLIT_LIMITS)
    # The spot pool (12) is full; the on-demand pool (8) is empty.
    usage['clusters'] = [
        _v4_cluster('alice', True, 'a'),
        _v4_cluster('bob', True, 'b'),
        _v4_cluster('carol', True, 'c'),
    ]
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_request('dave', 'tpu-v4-8', use_spot=True))
    assert str(exc_info.value).startswith('[tpu-quota v4-spot under-share]')
    assert 'the pool is full (12/12)' in str(exc_info.value)
    _apply(_request('dave', 'tpu-v4-8', cluster_name='od'))
    assert usage['admitted'][-1]['demand'] == {'v4': 4}


def test_spot_counts_against_family_without_spot_key(quota_file, usage):
    quota_file(_SPLIT_LIMITS)
    # No v5p-spot key: on-demand and spot v5p share the v5p pool of 8.
    spot = _cluster('alice', {'tpu-v5p-8': 1}, name='spot')
    spot['handle'].launched_resources.use_spot = True
    usage['clusters'] = [spot, _cluster('bob', {'tpu-v5p-8': 1}, name='od')]
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_request('carol', 'tpu-v5p-8', use_spot=True))
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_request('carol', 'tpu-v5p-8'))


def test_spot_borrower_yields_only_to_spot_waiters(quota_file, usage):
    quota_file(_SPLIT_LIMITS)
    usage['clusters'] = [_v4_cluster('bob', True, 'b')]
    usage['parked'] = [_parked('carol-id', '[tpu-quota v4 under-share] ...')]
    # bob is at his spot share; an on-demand waiter does not make him yield.
    _apply(_request('bob', 'tpu-v4-8', use_spot=True))
    usage['parked'] = [
        _parked('carol-id', '[tpu-quota v4-spot under-share] ...')
    ]
    with pytest.raises(exceptions.ExecutionPausedError, match='Yielding'):
        _apply(_request('bob', 'tpu-v4-8', use_spot=True))


_QUEUED_LIMITS = {
    'unit': 'chips',
    'pool': {
        'v4-spot': 1000
    },
    'queued_resources': {
        'default': 3,
        'europe-west4-a': 5,
    },
}


def _queued_task(zone=None,
                 region=None,
                 queued_resource=True,
                 num_nodes=1,
                 candidates=1):
    """A task stand-in; real Resources would validate the zone against the
    catalog."""
    args = {'gcp_queued_resource': True} if queued_resource else {}
    resources = [
        SimpleNamespace(accelerators={'tpu-v4-8': 1},
                        use_spot=True,
                        zone=zone,
                        region=region,
                        accelerator_args=args) for _ in range(candidates)
    ]
    return SimpleNamespace(resources=resources, num_nodes=num_nodes, name=None)


def _queued_request(user, task, cluster_name=None):
    request = _request(user, 'tpu-v4-8', cluster_name=cluster_name)
    request.task = task
    return request


def test_queued_limit_falls_back_to_default():
    quota = tpu_quota.Quota.from_dict(_QUEUED_LIMITS)
    assert quota.queued_limit('europe-west4-a') == 5
    assert quota.queued_limit('us-central2-b') == 3
    assert tpu_quota.Quota.from_dict(_LIMITS).queued_limit('x') is None


def test_task_queued_demand(monkeypatch):
    assert tpu_quota.task_queued_demand(
        _queued_task(zone='us-central2-b',
                     num_nodes=2)) == (['us-central2-b'], 2)
    assert tpu_quota.task_queued_demand(
        _queued_task(zone='us-central2-b', queued_resource=False)) is None
    assert tpu_quota.task_queued_demand(_queued_task()) is None
    assert tpu_quota.task_queued_demand(
        _queued_task(zone='us-central2-b', candidates=2)) is None

    from sky import catalog  # pylint: disable=import-outside-toplevel

    def region_zones(acc_name, acc_count, use_spot, clouds=None):
        del acc_name, acc_count, use_spot, clouds
        zone = lambda name: SimpleNamespace(name=name)
        return [
            SimpleNamespace(
                name='us-central2',
                zones=[zone('us-central2-b'),
                       zone('us-central2-a')]),
            SimpleNamespace(name='europe-west4',
                            zones=[zone('europe-west4-a')]),
        ]

    monkeypatch.setattr(catalog, 'get_region_zones_for_accelerators',
                        region_zones)
    assert tpu_quota.task_queued_demand(_queued_task(
        region='us-central2')) == (['us-central2-a', 'us-central2-b'], 1)


def test_parks_when_zone_queue_is_full(quota_file, usage):
    quota_file(_QUEUED_LIMITS)
    usage['queued']['us-central2-b'] = (3, {})
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))
    message = str(exc_info.value)
    assert message.startswith('[tpu-quota queued:us-central2-b under-share] '
                              '[tpu-quota queued-resources]')
    assert 'us-central2-b: bob at 0/-, zone at 3/3' in message
    assert not usage['admitted']
    # A parked queued-resource request does not make borrowers yield.
    assert not tpu_quota.under_share_waiters('v4-spot', 'other')


def test_admits_and_reserves_when_zone_has_room(quota_file, usage):
    quota_file(_QUEUED_LIMITS)
    usage['queued']['us-central2-b'] = (2, {})
    _apply(
        _queued_request('bob',
                        _queued_task(zone='us-central2-b'),
                        cluster_name='w1'))
    assert usage['admitted'][-1]['queued'] == {
        'zone': 'us-central2-b',
        'count': 1
    }
    assert usage['admitted'][-1]['demand'] == {'v4-spot': 4}
    # Two nodes need two requests, which do not fit.
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(
            _queued_request('bob',
                            _queued_task(zone='us-central2-b', num_nodes=2)))


def test_queue_cap_applies_to_ungoverned_families(quota_file, usage):
    quota_file({'unit': 'chips', 'queued_resources': {'default': 1}})
    usage['queued']['us-central2-b'] = (1, {})
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


def test_admits_when_any_candidate_zone_has_room(quota_file, usage):
    quota_file(_QUEUED_LIMITS)
    usage['queued']['us-central2-a'] = (3, {})
    usage['queued']['us-central2-b'] = (0, {})
    task = _queued_task(zone='us-central2-a')
    task.resources[0].zone = None
    with mock.patch.object(tpu_quota,
                           'task_queued_demand',
                           return_value=(['us-central2-a',
                                          'us-central2-b'], 1)):
        _apply(_queued_request('bob', task, cluster_name='w1'))
    # The zone is not known, so nothing is reserved.
    assert 'queued' not in usage['admitted'][-1]


def test_ungoverned_zone_is_not_gated(quota_file, usage):
    quota_file({
        'unit': 'chips',
        'pool': {
            'v4-spot': 1000
        },
        'queued_resources': {
            'europe-west4-a': 1
        },
    })
    usage['queued']['us-central2-b'] = (500, {})
    _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))
    assert 'queued' not in usage['admitted'][-1]


def test_listing_failure_parks(quota_file, usage):
    quota_file(_QUEUED_LIMITS)
    usage['queued']['us-central2-b'] = RuntimeError('unreachable')
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='Failed to list the queued resources'):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


def test_queued_usage_counts_unlisted_reservations(usage):
    listed = _cluster('bob', {'tpu-v4-8': 1}, name='listed')
    listed['handle'].cluster_name_on_cloud = 'listed-abcd'
    unlisted = _cluster('bob', {'tpu-v4-8': 1},
                        name='unlisted',
                        status=status_lib.ClusterStatus.INIT)
    unlisted['handle'].cluster_name_on_cloud = 'unlisted-abcd'
    unlisted['handle'].launched_resources.zone = 'us-central2-b'
    unlisted['handle'].launched_resources.accelerator_args = {
        'gcp_queued_resource': True
    }
    usage['clusters'] = [listed, unlisted]
    usage['queued']['us-central2-b'] = (4, {
        'listed-abcd': ['ACTIVE'],
        'orphan-1234': ['WAITING_FOR_RESOURCES'] * 3
    })

    def running(request_id, cluster, zone='us-central2-b'):
        request = _running(request_id,
                           user='bob',
                           demand={'v4-spot': 4},
                           cluster=cluster)
        reservation = json.loads(
            request.status_msg[len('[tpu-quota admitted] '):])
        reservation['queued'] = {'zone': zone, 'count': 1}
        request.status_msg = f'[tpu-quota admitted] {json.dumps(reservation)}'
        return request

    usage['running'] = [
        # Its queued resource is listed: GCP's count includes it.
        running('r1', 'listed'),
        # Its cluster exists but has no queued resource listed yet: the
        # cluster counts it, not the reservation.
        running('r2', 'unlisted'),
        # Its cluster is not visible yet.
        running('r3', 'not-yet'),
        # Another zone.
        running('r4', 'elsewhere', zone='europe-west4-a'),
    ]
    # 4 listed (1 of bob's, 3 orphaned) + bob's 2 unlisted reservations.
    assert tpu_quota.queued_snapshot('us-central2-b')[:2] == (6, {'bob': 3})


def test_zone_queued_resources_counts_every_request(monkeypatch):
    pages = [{
        'queuedResources': [
            {
                'state': {
                    'state': 'ACTIVE'
                },
                'tpu': {
                    'nodeSpec': [{
                        'node': {
                            'labels': {
                                'ray-cluster-name': 'a-1'
                            }
                        }
                    }]
                }
            },
            {
                'tpu': {
                    'nodeSpec': [{
                        'node': {}
                    }]
                }
            },
        ]
    }, {
        'queuedResources': [{
            'tpu': {
                'nodeSpec': [{
                    'node': {
                        'labels': {
                            'ray-cluster-name': 'b-2'
                        }
                    }
                }]
            }
        }]
    }]
    requests = [mock.MagicMock(), mock.MagicMock()]
    for request, page in zip(requests, pages):
        request.execute.return_value = page
    queued_resources = mock.MagicMock()
    queued_resources.list.return_value = requests[0]
    queued_resources.list_next.side_effect = [requests[1], None]
    resource = mock.MagicMock()
    resource.projects.return_value.locations.return_value.queuedResources.\
        return_value = queued_resources
    # pylint: disable=import-outside-toplevel
    from sky.provision.gcp import instance_utils
    monkeypatch.setattr(instance_utils.GCPTPUVMInstance, 'load_resource',
                        lambda: resource)
    monkeypatch.setattr(GCP, 'get_project_id', lambda *a, **k: 'proj')
    assert tpu_quota._zone_queued_resources(  # pylint: disable=protected-access
        'us-central2-b') == (3, {
            'a-1': ['ACTIVE'],
            'b-2': ['']
        })
    queued_resources.list.assert_called_once_with(
        parent='projects/proj/locations/us-central2-b')


_PER_USER_QUEUED_LIMITS = {
    'unit': 'chips',
    'queued_resources': {
        'default': 10,
    },
    'per_user_queued_resources': {
        'default': {
            'default': 2,
            'europe-west4-a': 5,
        },
        'alice': {
            'default': 4,
        },
    },
}


def test_queued_user_limit_fallbacks():
    quota = tpu_quota.Quota.from_dict(_PER_USER_QUEUED_LIMITS)
    assert quota.queued_user_limit('bob', 'us-central2-b') == 2
    assert quota.queued_user_limit('bob', 'europe-west4-a') == 5
    # alice's own default wins over the default entry's zone key.
    assert quota.queued_user_limit('alice', 'europe-west4-a') == 4
    assert tpu_quota.Quota.from_dict(_QUEUED_LIMITS).queued_user_limit(
        'bob', 'us-central2-b') is None
    assert tpu_quota.Quota.from_dict({
        'per_user_queued_resources': {
            'default': {
                'default': 1
            }
        }
    }).governs_queued_resources
    assert not quota.reclaim_queued_resources
    assert tpu_quota.Quota.from_dict({
        'reclaim_queued_resources': True
    }).reclaim_queued_resources
    with pytest.raises(ValueError, match='true or false'):
        tpu_quota.Quota.from_dict({'reclaim_queued_resources': 'yes'})


def _owned(name, user, name_on_cloud):
    record = _cluster(user, {'tpu-v4-8': 1}, name=name)
    record['handle'].cluster_name_on_cloud = name_on_cloud
    return record


def _waiting(n=1):
    return ['WAITING_FOR_RESOURCES'] * n


def test_queued_snapshot_lists_holdings(usage):
    usage['clusters'] = [
        _owned('w1', 'bob', 'w1-abcd'),
        _owned('w2', 'alice', 'w2-abcd'),
    ]
    usage['queued']['us-central2-b'] = (4, {
        'w1-abcd': ['ACTIVE'],
        'w2-abcd': _waiting(2),
        'orphan': _waiting(),
    })
    used, by_user, holdings = tpu_quota.queued_snapshot('us-central2-b')
    assert used == 4
    assert by_user == {'bob': 1, 'alice': 2}
    assert sorted((h.user, h.cluster, h.active) for h in holdings) == [
        ('alice', 'w2', False),
        ('bob', 'w1', True),
    ]


def test_user_over_share_borrows_while_zone_has_room(quota_file, usage):
    quota_file(_PER_USER_QUEUED_LIMITS)
    usage['clusters'] = [
        _owned('w1', 'bob', 'w1-abcd'),
        _owned('w2', 'bob', 'w2-abcd'),
    ]
    usage['queued']['us-central2-b'] = (3, {
        'w1-abcd': _waiting(),
        'w2-abcd': _waiting(),
        'orphan': _waiting(),
    })
    _apply(
        _queued_request('bob',
                        _queued_task(zone='us-central2-b'),
                        cluster_name='w3'))
    assert usage['admitted'][-1]['queued'] == {
        'zone': 'us-central2-b',
        'count': 1
    }


def test_borrower_yields_to_waiter_within_share(quota_file, usage):
    quota_file(_PER_USER_QUEUED_LIMITS)
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (2, {'w1-abcd': _waiting(2)})
    usage['parked'] = [
        _parked('carol-id', '[tpu-quota queued:us-central2-b under-share] ...'),
    ]
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))
    message = str(exc_info.value)
    assert message.startswith('[tpu-quota queued:us-central2-b over-share]')
    assert 'users within their share wait for this zone' in message
    # A waiter for another zone does not make bob yield.
    usage['parked'] = [
        _parked('carol-id',
                '[tpu-quota queued:europe-west4-a under-share] ...'),
    ]
    _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


def test_reservations_count_against_user_share(quota_file, usage):
    quota_file(_PER_USER_QUEUED_LIMITS)
    request = _running('r1', user='bob', demand={}, cluster='w9')
    reservation = json.loads(request.status_msg[len('[tpu-quota admitted] '):])
    reservation['queued'] = {'zone': 'us-central2-b', 'count': 2}
    request.status_msg = f'[tpu-quota admitted] {json.dumps(reservation)}'
    usage['running'] = [request]
    usage['parked'] = [
        _parked('carol-id', '[tpu-quota queued:us-central2-b under-share] ...'),
    ]
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='bob at 2/2, zone at 2/10'):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


@pytest.fixture
def reclaims(monkeypatch):
    calls = []

    def reclaim(zone, needed, holdings, by_user, share_of, for_user,
                job_records):
        calls.append({
            'zone': zone,
            'needed': needed,
            'holdings': sorted(h.cluster for h in holdings),
            'by_user': by_user,
            'bob_share': share_of('bob'),
            'for_user': for_user,
        })
        return needed

    monkeypatch.setattr(tpu_quota, 'reclaim_queued', reclaim)
    return calls


def test_waiter_within_share_reclaims_when_zone_full(quota_file, usage,
                                                     reclaims):
    quota_file({**_PER_USER_QUEUED_LIMITS, 'reclaim_queued_resources': True})
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (10, {
        'w1-abcd': _waiting(4),
        'orphan': _waiting(6)
    })
    with pytest.raises(exceptions.ExecutionPausedError) as exc_info:
        _apply(_queued_request('carol', _queued_task(zone='us-central2-b')))
    message = str(exc_info.value)
    assert message.startswith('[tpu-quota queued:us-central2-b under-share]')
    assert 'reclaiming 1 borrowed request(s) in us-central2-b' in message
    assert reclaims == [{
        'zone': 'us-central2-b',
        'needed': 1,
        'holdings': ['w1'],
        'by_user': {
            'bob': 4
        },
        'bob_share': 2,
        'for_user': 'carol',
    }]
    assert not usage['admitted']


def test_no_reclaim_when_disabled_or_over_share(quota_file, usage, reclaims):
    quota_file(_PER_USER_QUEUED_LIMITS)
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (10, {'w1-abcd': _waiting(10)})
    with pytest.raises(exceptions.ExecutionPausedError):
        _apply(_queued_request('carol', _queued_task(zone='us-central2-b')))
    assert not reclaims
    # bob is over his share, so a full zone does not reclaim for him.
    quota_file({**_PER_USER_QUEUED_LIMITS, 'reclaim_queued_resources': True})
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='queued:us-central2-b over-share'):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))
    assert not reclaims


def test_share_alone_gates_zone_without_zone_cap(quota_file, usage):
    quota_file({
        'unit': 'chips',
        'per_user_queued_resources': {
            'default': {
                'default': 1
            }
        },
    })
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (40, {'w1-abcd': _waiting()})
    # No zone cap: bob borrows freely unless someone within their share waits.
    _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))
    usage['parked'] = [
        _parked('carol-id', '[tpu-quota queued:us-central2-b under-share] ...'),
    ]
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='bob at 1/1, zone at 40/-'):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


def test_unavailable_zone_is_not_gated(quota_file, usage):
    quota_file(_QUEUED_LIMITS)
    error = RuntimeError('Location us-central1-b is not found or access is '
                         'unauthorized.')
    error.resp = SimpleNamespace(status=403)
    usage['queued']['us-central2-b'] = error
    _apply(
        _queued_request('bob',
                        _queued_task(zone='us-central2-b'),
                        cluster_name='w1'))
    assert 'queued' not in usage['admitted'][-1]
    # Any other listing failure still parks.
    error.resp = SimpleNamespace(status=500)
    with pytest.raises(exceptions.ExecutionPausedError,
                       match='Failed to list the queued resources'):
        _apply(_queued_request('bob', _queued_task(zone='us-central2-b')))


def test_job_cluster_launch_is_gated_on_queued_resources_only(
        quota_file, usage):
    quota_file({
        **_PER_USER_QUEUED_LIMITS, 'pool': {
            'v4-spot': 4
        },
        'per_user': {
            'default': {
                'v4-spot': 4
            }
        }
    })
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (10, {'w1-abcd': _waiting(10)})
    launch_cluster = request_names.AdminPolicyRequestName.JOBS_LAUNCH_CLUSTER
    request = _queued_request('bob', _queued_task(zone='us-central2-b'))
    request.request_name = launch_cluster
    # The zone is full: a job's cluster launch (a job back from a reclaim or
    # a preemption) waits like any other launch.
    with pytest.raises(exceptions.ExecutionPausedError, match='zone at 10/10'):
        _apply(request)
    # With room, it is admitted without being gated on TPU shares, though
    # bob's v4-spot share is already in use: the job's submission was gated.
    usage['queued']['us-central2-b'] = (1, {'w1-abcd': _waiting()})
    usage['clusters'].append(_cluster('bob', {'tpu-v4-8': 1}, name='w2'))
    usage['clusters'][-1]['handle'].launched_resources.use_spot = True
    _apply(request)
    assert usage['admitted'][-1]['demand'] == {}
    # A job's submission is not gated on queued resources.
    request.request_name = request_names.AdminPolicyRequestName.JOBS_LAUNCH
    usage['queued']['us-central2-b'] = (10, {'w1-abcd': _waiting(10)})
    with pytest.raises(exceptions.ExecutionPausedError, match='v4-spot'):
        _apply(request)


def test_launching_cluster_counts_before_gcp_lists_it(usage):
    """A launch waiting for TPU capacity is not RUNNING and carries no
    reservation, and GCP lists its request a while after creating it: its
    cluster counts it meanwhile."""
    waiting = _owned('c1', 'carol', 'c1-abcd')
    waiting['status'] = status_lib.ClusterStatus.INIT
    waiting['num_nodes'] = 2
    waiting['handle'].launched_resources.zone = 'us-central2-b'
    waiting['handle'].launched_resources.accelerator_args = {
        'gcp_queued_resource': True
    }
    elsewhere = _owned('c2', 'carol', 'c2-abcd')
    elsewhere['handle'].launched_resources.zone = 'europe-west4-a'
    elsewhere['handle'].launched_resources.accelerator_args = {
        'gcp_queued_resource': True
    }
    not_queued = _owned('c3', 'carol', 'c3-abcd')
    not_queued['handle'].launched_resources.zone = 'us-central2-b'
    not_queued['handle'].launched_resources.accelerator_args = {}
    usage['clusters'] = [waiting, elsewhere, not_queued]
    usage['queued']['us-central2-b'] = (5, {'other': _waiting(5)})
    used, by_user, holdings = tpu_quota.queued_snapshot('us-central2-b')
    assert used == 7
    assert by_user == {'carol': 2}
    assert [(h.cluster, h.states, h.active) for h in holdings
           ] == [('c1', ['PENDING', 'PENDING'], False)]
    # Once GCP lists it, it counts once.
    usage['queued']['us-central2-b'] = (7, {
        'other': _waiting(5),
        'c1-abcd': _waiting(2)
    })
    assert tpu_quota.queued_snapshot('us-central2-b')[:2] == (7, {'carol': 2})


def _launching(name, user, zone='us-central2-b'):
    record = _owned(name, user, f'{name}-abcd')
    record['status'] = status_lib.ClusterStatus.INIT
    record['handle'].launched_resources.zone = zone
    record['handle'].launched_resources.accelerator_args = {
        'gcp_queued_resource': True
    }
    return record


def test_relaunch_does_not_count_its_own_cluster(quota_file, usage):
    quota_file(_PER_USER_QUEUED_LIMITS)
    # alice's job cluster lost its request (a reclaim or a preemption) and
    # its record is back in INIT while the controller relaunches it.
    usage['clusters'] = [_launching('j1', 'alice')]
    usage['queued']['us-central2-b'] = (9, {'other': _waiting(9)})
    _apply(
        _queued_request('alice',
                        _queued_task(zone='us-central2-b'),
                        cluster_name='j1'))
    assert usage['admitted'][-1]['queued'] == {
        'zone': 'us-central2-b',
        'count': 1
    }
    # Another launch still counts j1's pending request.
    with pytest.raises(exceptions.ExecutionPausedError, match='zone at 10/10'):
        _apply(
            _queued_request('bob',
                            _queued_task(zone='us-central2-b'),
                            cluster_name='b1'))


def test_launch_on_cluster_holding_requests_is_not_gated(quota_file, usage):
    quota_file(_PER_USER_QUEUED_LIMITS)
    usage['clusters'] = [_owned('w1', 'bob', 'w1-abcd')]
    usage['queued']['us-central2-b'] = (10, {'w1-abcd': ['ACTIVE']})
    # `sky launch` on bob's cluster that is up: no new request.
    _apply(
        _queued_request('bob',
                        _queued_task(zone='us-central2-b'),
                        cluster_name='w1'))
    assert 'queued' not in usage['admitted'][-1]


def test_stale_init_record_without_active_launch_is_not_counted(usage):
    stale = _launching('j1', 'alice')
    live = _launching('j2', 'alice')
    usage['clusters'] = [stale, live]
    usage['launching'] = {'j2'}
    usage['queued']['us-central2-b'] = (3, {'other': _waiting(3)})
    used, by_user, holdings = tpu_quota.queued_snapshot('us-central2-b')
    assert (used, by_user) == (4, {'alice': 1})
    assert [h.cluster for h in holdings] == ['j2']


def test_request_db_names_match_what_the_executor_stores():
    """The filters must use the stored names, which carry the 'sky.' prefix:
    with the bare names, no parked or running request was ever found."""
    assert tpu_quota._GATED_REQUEST_DB_NAMES == (
        'sky.launch',  # pylint: disable=protected-access
        'sky.jobs.launch')


# ====== Reclaiming borrowed queued-resource requests ======
H = tpu_quota.Holding
WAIT = 'WAITING_FOR_RESOURCES'


@pytest.fixture
def reclaims_file(tmp_path, monkeypatch):
    path = tmp_path / 'reclaims.json'
    monkeypatch.setattr(tpu_quota, 'RECLAIMS_FILE', str(path))
    return path


def _all(holding):
    return tpu_quota.Victim(holding, tpu_quota.KIND_POOL_WORKER, 'p', 1)


def _shares(**shares):
    return lambda user: shares.get(user)


def test_holding_active():
    assert H('a', 'c', 'c-x', [WAIT, 'ACTIVE']).active
    assert not H('a', 'c', 'c-x', [WAIT]).active


def test_choose_victims_waiting_before_running_most_over_first():
    holdings = [
        H('bob', 'b-run', 'x', ['ACTIVE']),
        H('bob', 'b-wait', 'x', [WAIT]),
        H('dave', 'd-wait', 'x', [WAIT]),
        H('dave', 'd-run', 'x', ['ACTIVE']),
        H('carol', 'c-wait', 'x', [WAIT]),
    ]
    by_user = {'bob': 5, 'dave': 3, 'carol': 2, 'erin': 9}
    victims = tpu_quota.choose_victims(holdings, by_user,
                                       _shares(bob=2, dave=2, carol=2), 3,
                                       'erin', [], _all)
    # bob is 3 over, dave 1 over, carol at her share; erin is the waiter.
    assert [v.holding.cluster for v in victims] == ['b-wait', 'b-run', 'd-wait']


def test_choose_victims_never_below_share():
    holdings = [
        H('bob', 'b1', 'x', [WAIT]),
        H('bob', 'b2', 'x', [WAIT]),
        H('bob', 'big', 'x', [WAIT, WAIT]),
    ]
    victims = tpu_quota.choose_victims(holdings, {'bob': 4}, _shares(bob=3), 5,
                                       'carol', [], _all)
    # bob is 1 over: one single-request cluster goes, never the 2-request one.
    assert [v.holding.cluster for v in victims] == ['b1']


def test_choose_victims_skips_unclassified_excluded_and_unshared():
    holdings = [
        H('bob', 'plain', 'x', [WAIT]),
        H('bob', 'pending', 'x', [WAIT]),
        H('bob', 'worker', 'x', [WAIT]),
        H('nocap', 'n1', 'x', [WAIT]),
    ]

    def classify(holding):
        return None if holding.cluster == 'plain' else _all(holding)

    victims = tpu_quota.choose_victims(holdings, {
        'bob': 9,
        'nocap': 9
    }, _shares(bob=1), 5, 'carol', ['pending'], classify)
    assert [v.holding.cluster for v in victims] == ['worker']


def test_classifier(monkeypatch):
    monkeypatch.setattr(tpu_quota, '_pool_workers',
                        lambda: {'ellie-v4-spot-7': ('ellie-v4-spot', 7)})
    classify = tpu_quota.victim_classifier([
        {
            'current_cluster_name': 'job-12',
            'pool': None
        },
        {
            'current_cluster_name': 'pooled-job',
            'pool': 'ellie-v4-spot'
        },
        {
            'current_cluster_name': None,
            'task_name': 'harvest',
            'job_id': 4198,
            'pool': None
        },
    ])
    worker = classify(H('bob', 'ellie-v4-spot-7', 'x', [WAIT]))
    assert (worker.kind, worker.pool, worker.replica_id) == ('pool-worker',
                                                             'ellie-v4-spot', 7)
    assert classify(H('bob', 'job-12', 'x', [WAIT])).kind == 'job-cluster'
    named = managed_job_utils.generate_managed_job_cluster_name('harvest', 4198)
    assert classify(H('bob', named, 'x', [WAIT])).kind == 'job-cluster'
    # Any other cluster, such as one from `sky launch`, is reclaimable too.
    assert classify(H('bob', 'pooled-job', 'x', [WAIT])).kind == 'cluster'
    assert classify(H('bob', 'my-dev-box', 'x', [WAIT])).kind == 'cluster'


def test_terminate_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(tpu_quota, '_terminate_pool_worker',
                        lambda pool, rid: calls.append(('pool', pool, rid)))
    monkeypatch.setattr(tpu_quota, '_terminate_cluster',
                        lambda cluster: calls.append(('cluster', cluster)))
    tpu_quota.terminate_victim(
        tpu_quota.Victim(H('b', 'w', 'x', [WAIT]), 'pool-worker', 'p', 3))
    tpu_quota.terminate_victim(
        tpu_quota.Victim(H('b', 'j', 'x', [WAIT]), 'job-cluster'))
    tpu_quota.terminate_victim(
        tpu_quota.Victim(H('b', 'c', 'x', [WAIT]), 'cluster'))
    assert calls == [('pool', 'p', 3), ('cluster', 'j'), ('cluster', 'c')]


def test_terminate_pool_worker_posts_to_controller(monkeypatch):
    # pylint: disable=import-outside-toplevel
    from sky.serve import serve_state
    from sky.serve import serve_utils
    monkeypatch.setattr(serve_state, 'get_service_from_name',
                        lambda name: {'controller_port': 20002})
    post = mock.MagicMock(
        return_value=SimpleNamespace(status_code=200, text='ok'))
    monkeypatch.setattr(serve_utils, '_post_to_controller_with_retry', post)
    tpu_quota._terminate_pool_worker('pool', 4)  # pylint: disable=protected-access
    post.assert_called_once_with('pool',
                                 20002,
                                 '/controller/terminate_replica',
                                 json={
                                     'replica_id': 4,
                                     'purge': False
                                 })
    post.return_value = SimpleNamespace(status_code=409, text='in use')
    with pytest.raises(RuntimeError, match='refused'):
        tpu_quota._terminate_pool_worker('pool', 4)  # pylint: disable=protected-access


def test_terminate_cluster_submits_down_in_background(monkeypatch):
    # pylint: disable=import-outside-toplevel
    from sky.client import sdk
    calls = []
    monkeypatch.setattr(sdk, 'down', lambda cluster: calls.append(
        ('down', cluster)) or 'r1')
    monkeypatch.setattr(sdk, 'stream_and_get', lambda request_id: calls.append(
        ('wait', request_id)))
    started = []

    class FakeThread:

        def __init__(self, target, name, daemon):
            del daemon
            self.target = target
            started.append(name)

        def start(self):
            self.target()

    monkeypatch.setattr(tpu_quota.threading, 'Thread', FakeThread)
    tpu_quota._terminate_cluster('job-12')  # pylint: disable=protected-access
    assert started == ['tpu-reclaim-job-12']
    assert calls == [('down', 'job-12'), ('wait', 'r1')]

    # A failed teardown is logged, not raised into the policy.
    def down(cluster):
        raise RuntimeError('server unreachable')

    monkeypatch.setattr(sdk, 'down', down)
    tpu_quota._terminate_cluster('job-13')  # pylint: disable=protected-access


def test_reclaim_records_and_dedupes(reclaims_file, monkeypatch):
    terminated = []
    monkeypatch.setattr(tpu_quota, 'terminate_victim',
                        lambda v: terminated.append(v.holding.cluster))
    monkeypatch.setattr(tpu_quota, 'victim_classifier', lambda jobs: _all)
    monkeypatch.setattr(tpu_quota.time, 'time', lambda: 1000.0)
    holdings = [H('bob', 'b1', 'x', [WAIT]), H('bob', 'b2', 'x', [WAIT])]
    by_user = {'bob': 4}
    assert tpu_quota.reclaim_queued('z', 1, holdings, by_user, _shares(bob=2),
                                    'carol', []) == 1
    assert terminated == ['b1']
    record = json.loads(reclaims_file.read_text())
    assert record['b1']['zone'] == 'z'
    assert record['b1']['for_user'] == 'carol'
    assert record['b1']['count'] == 1
    # The retry sees b1 in flight and starts nothing new for the same need.
    assert tpu_quota.reclaim_queued('z', 1, holdings, by_user, _shares(bob=2),
                                    'carol', []) == 1
    assert terminated == ['b1']
    # A larger need reclaims only the difference, never b1 again.
    assert tpu_quota.reclaim_queued('z', 2, holdings, by_user, _shares(bob=2),
                                    'carol', []) == 2
    assert terminated == ['b1', 'b2']


def test_reclaim_failure_is_not_recorded(reclaims_file, monkeypatch):

    def terminate(victim):
        raise RuntimeError('controller down')

    monkeypatch.setattr(tpu_quota, 'terminate_victim', terminate)
    monkeypatch.setattr(tpu_quota, 'victim_classifier', lambda jobs: _all)
    assert tpu_quota.reclaim_queued('z', 1,
                                    [H('bob', 'b1', 'x', [WAIT])], {'bob': 4},
                                    _shares(bob=2), 'carol', []) == 0
    assert not reclaims_file.exists()


def test_in_flight_prunes_finished_and_timed_out(reclaims_file):
    reclaims_file.write_text(
        json.dumps({
            'gone': {
                'zone': 'z',
                'started_at': 900,
                'count': 1
            },
            'old': {
                'zone': 'z',
                'started_at': 0,
                'count': 1
            },
            'live': {
                'zone': 'z',
                'started_at': 900,
                'count': 2
            },
            'other-zone': {
                'zone': 'y',
                'started_at': 0,
                'count': 1
            },
        }))
    holdings = [H('bob', 'old', 'x', [WAIT]), H('bob', 'live', 'x', [WAIT])]
    pending = tpu_quota.reclaims_in_flight(
        'z', holdings, tpu_quota.RECLAIM_TIMEOUT_SECONDS + 100)
    assert list(pending) == ['live']
    # Another zone's records are kept untouched.
    assert sorted(json.loads(
        reclaims_file.read_text())) == ['live', 'other-zone']


def test_load_reclaims_tolerates_bad_file(reclaims_file):
    assert tpu_quota.load_reclaims() == {}
    reclaims_file.write_text('{')
    assert tpu_quota.load_reclaims() == {}
    reclaims_file.write_text('[]')
    assert tpu_quota.load_reclaims() == {}


def _stale_candidate(name, user='alice', zone='us-central2-b', queued=True):
    record = _cluster(user, {'tpu-v4-8': 1},
                      name=name,
                      status=status_lib.ClusterStatus.INIT)
    record['handle'].cluster_name_on_cloud = f'{name}-abcd'
    record['handle'].launched_resources.zone = zone
    record['handle'].launched_resources.use_spot = True
    record['handle'].launched_resources.accelerator_args = ({
        'gcp_queued_resource': True
    } if queued else {})
    return record


def test_init_record_holding_nothing_is_not_counted(usage):
    usage['clusters'] = [
        # Launch over, request gone: a leftover of a failed cleanup.
        _stale_candidate('stale'),
        # Launch over, but GCP still lists its request.
        _stale_candidate('held'),
        # Launch still active, request not listed yet.
        _stale_candidate('launching'),
        # Not a queued-resource cluster: counted as before.
        _stale_candidate('node', queued=False),
        _cluster('alice', {'tpu-v4-8': 1}, name='up'),
    ]
    usage['launching'] = {'launching'}
    usage['queued']['us-central2-b'] = (1, {'held-abcd': _waiting()})
    by_user, total = tpu_quota.current_usage('chips')
    # held, launching and node are spot v4-8s; up is on-demand.
    assert total == {'v4-spot': 12, 'v4': 4}
    assert by_user == {'alice': {'v4-spot': 12, 'v4': 4}}


def test_init_records_count_when_their_zone_cannot_be_listed(usage):
    usage['clusters'] = [_stale_candidate('stale')]
    usage['launching'] = set()
    usage['queued']['us-central2-b'] = RuntimeError('unreachable')
    assert tpu_quota.current_usage('chips')[1] == {'v4-spot': 4}


def test_stale_init_records_no_longer_park_launches(quota_file, usage):
    quota_file({
        'unit': 'chips',
        'pool': {
            'v4-spot': 8
        },
    })
    usage['clusters'] = [_stale_candidate(f's{i}') for i in range(5)]
    usage['launching'] = set()
    _apply(_request('bob', 'tpu-v4-8', use_spot=True))
