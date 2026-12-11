"""Tests for sky.policies.tpu_quota_reclaim."""
# pylint: disable=redefined-outer-name
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from sky.policies import tpu_quota_reclaim as reclaim_lib

H = reclaim_lib.Holding
WAIT = 'WAITING_FOR_RESOURCES'


@pytest.fixture
def reclaims_file(tmp_path, monkeypatch):
    path = tmp_path / 'reclaims.json'
    monkeypatch.setattr(reclaim_lib, 'RECLAIMS_FILE', str(path))
    return path


def _all(holding):
    return reclaim_lib.Victim(holding, reclaim_lib.KIND_POOL_WORKER, 'p', 1)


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
    victims = reclaim_lib.choose_victims(holdings, by_user,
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
    victims = reclaim_lib.choose_victims(holdings, {'bob': 4}, _shares(bob=3),
                                         5, 'carol', [], _all)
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

    victims = reclaim_lib.choose_victims(holdings, {
        'bob': 9,
        'nocap': 9
    }, _shares(bob=1), 5, 'carol', ['pending'], classify)
    assert [v.holding.cluster for v in victims] == ['worker']


def test_classifier(monkeypatch):
    monkeypatch.setattr(reclaim_lib, '_pool_workers',
                        lambda: {'ellie-v4-spot-7': ('ellie-v4-spot', 7)})
    classify = reclaim_lib.classifier([
        {
            'current_cluster_name': 'job-12',
            'pool': None
        },
        {
            'current_cluster_name': 'pooled-job',
            'pool': 'ellie-v4-spot'
        },
    ])
    worker = classify(H('bob', 'ellie-v4-spot-7', 'x', [WAIT]))
    assert (worker.kind, worker.pool, worker.replica_id) == ('pool-worker',
                                                             'ellie-v4-spot', 7)
    assert classify(H('bob', 'job-12', 'x', [WAIT])).kind == 'job-cluster'
    # Any other cluster, such as one from `sky launch`, is reclaimable too.
    assert classify(H('bob', 'pooled-job', 'x', [WAIT])).kind == 'cluster'
    assert classify(H('bob', 'my-dev-box', 'x', [WAIT])).kind == 'cluster'


def test_terminate_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(reclaim_lib, '_terminate_pool_worker',
                        lambda pool, rid: calls.append(('pool', pool, rid)))
    monkeypatch.setattr(reclaim_lib, '_terminate_cluster',
                        lambda cluster: calls.append(('cluster', cluster)))
    reclaim_lib.terminate(
        reclaim_lib.Victim(H('b', 'w', 'x', [WAIT]), 'pool-worker', 'p', 3))
    reclaim_lib.terminate(
        reclaim_lib.Victim(H('b', 'j', 'x', [WAIT]), 'job-cluster'))
    reclaim_lib.terminate(
        reclaim_lib.Victim(H('b', 'c', 'x', [WAIT]), 'cluster'))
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
    reclaim_lib._terminate_pool_worker('pool', 4)  # pylint: disable=protected-access
    post.assert_called_once_with('pool',
                                 20002,
                                 '/controller/terminate_replica',
                                 json={
                                     'replica_id': 4,
                                     'purge': False
                                 })
    post.return_value = SimpleNamespace(status_code=409, text='in use')
    with pytest.raises(RuntimeError, match='refused'):
        reclaim_lib._terminate_pool_worker('pool', 4)  # pylint: disable=protected-access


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

    monkeypatch.setattr(reclaim_lib.threading, 'Thread', FakeThread)
    reclaim_lib._terminate_cluster('job-12')  # pylint: disable=protected-access
    assert started == ['tpu-reclaim-job-12']
    assert calls == [('down', 'job-12'), ('wait', 'r1')]

    # A failed teardown is logged, not raised into the policy.
    def down(cluster):
        raise RuntimeError('server unreachable')

    monkeypatch.setattr(sdk, 'down', down)
    reclaim_lib._terminate_cluster('job-13')  # pylint: disable=protected-access


def test_reclaim_records_and_dedupes(reclaims_file, monkeypatch):
    terminated = []
    monkeypatch.setattr(reclaim_lib, 'terminate',
                        lambda v: terminated.append(v.holding.cluster))
    monkeypatch.setattr(reclaim_lib, 'classifier', lambda jobs: _all)
    monkeypatch.setattr(reclaim_lib.time, 'time', lambda: 1000.0)
    holdings = [H('bob', 'b1', 'x', [WAIT]), H('bob', 'b2', 'x', [WAIT])]
    by_user = {'bob': 4}
    assert reclaim_lib.reclaim('z', 1, holdings, by_user, _shares(bob=2),
                               'carol', []) == 1
    assert terminated == ['b1']
    record = json.loads(reclaims_file.read_text())
    assert record['b1']['zone'] == 'z'
    assert record['b1']['for_user'] == 'carol'
    assert record['b1']['count'] == 1
    # The retry sees b1 in flight and starts nothing new for the same need.
    assert reclaim_lib.reclaim('z', 1, holdings, by_user, _shares(bob=2),
                               'carol', []) == 1
    assert terminated == ['b1']
    # A larger need reclaims only the difference, never b1 again.
    assert reclaim_lib.reclaim('z', 2, holdings, by_user, _shares(bob=2),
                               'carol', []) == 2
    assert terminated == ['b1', 'b2']


def test_reclaim_failure_is_not_recorded(reclaims_file, monkeypatch):

    def terminate(victim):
        raise RuntimeError('controller down')

    monkeypatch.setattr(reclaim_lib, 'terminate', terminate)
    monkeypatch.setattr(reclaim_lib, 'classifier', lambda jobs: _all)
    assert reclaim_lib.reclaim('z', 1, [H('bob', 'b1', 'x', [WAIT])],
                               {'bob': 4}, _shares(bob=2), 'carol', []) == 0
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
    pending = reclaim_lib.in_flight('z', holdings,
                                    reclaim_lib.RECLAIM_TIMEOUT_SECONDS + 100)
    assert list(pending) == ['live']
    # Another zone's records are kept untouched.
    assert sorted(json.loads(
        reclaims_file.read_text())) == ['live', 'other-zone']


def test_load_reclaims_tolerates_bad_file(reclaims_file):
    assert reclaim_lib.load_reclaims() == {}
    reclaims_file.write_text('{')
    assert reclaim_lib.load_reclaims() == {}
    reclaims_file.write_text('[]')
    assert reclaim_lib.load_reclaims() == {}
