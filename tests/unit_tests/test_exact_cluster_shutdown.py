"""Cluster identity and transport checks for exact teardown."""
import contextlib
import inspect
from unittest import mock

import pytest

from sky import core
from sky import exceptions
from sky import global_user_state
from sky.backends import backend_utils
from sky.backends import cloud_vm_ray_backend
from sky.client import sdk
from sky.server import common
from sky.server import rest
from sky.utils import locks


@pytest.mark.parametrize('current', [None, 'replacement', 'expected'])
def test_exact_shutdown_checks_hash_inside_native_lock(monkeypatch, current):
    backend = cloud_vm_ray_backend.CloudVmRayBackend()
    handle = mock.Mock(spec=cloud_vm_ray_backend.CloudVmRayResourceHandle)
    active_locks = []
    termination_lock = backend_utils.cluster_teardown_lock_id('worker')
    status_lock = backend_utils.cluster_status_lock_id('worker')

    @contextlib.contextmanager
    def lock(lock_id, timeout):
        assert timeout > 0
        active_locks.append(lock_id)
        try:
            yield
        finally:
            active_locks.remove(lock_id)

    def get_cluster(name):
        assert name == 'worker'
        assert active_locks == [termination_lock, status_lock]
        if current is None:
            return None
        return {'cluster_hash': current, 'handle': handle}

    def teardown():
        assert active_locks == [termination_lock, status_lock]

    teardown_mock = mock.Mock(side_effect=lambda *args, **kwargs: teardown())
    identity = mock.Mock()
    monkeypatch.setattr(locks, 'get_lock', lock)
    monkeypatch.setattr(global_user_state, 'get_cluster_from_name', get_cluster)
    monkeypatch.setattr(backend_utils, 'check_owner_identity', identity)
    monkeypatch.setattr(backend, 'teardown_no_lock', teardown_mock)

    if current == 'expected':
        backend.teardown_exact('worker', 'expected')
        identity.assert_called_once_with('worker')
        teardown_mock.assert_called_once_with(handle,
                                              terminate=True,
                                              cancel_cluster_requests=False)
    else:
        with pytest.raises(exceptions.StaleResourceIncarnationError):
            backend.teardown_exact('worker', 'expected')
        identity.assert_not_called()
        teardown_mock.assert_not_called()
    assert not active_locks


def test_legacy_teardown_obeys_outer_lock(monkeypatch):
    backend = cloud_vm_ray_backend.CloudVmRayBackend()
    handle = mock.Mock(spec=cloud_vm_ray_backend.CloudVmRayResourceHandle)
    handle.cluster_name = 'worker'
    lock = mock.MagicMock()
    get_lock = mock.Mock(return_value=lock)
    teardown = mock.Mock()
    monkeypatch.setattr(locks, 'get_lock', get_lock)
    monkeypatch.setattr(backend, '_teardown_legacy', teardown)
    backend.teardown(handle, terminate=True, purge=False)
    get_lock.assert_called_once_with(
        backend_utils.cluster_teardown_lock_id('worker'),
        timeout=backend_utils.CLUSTER_STATUS_LOCK_TIMEOUT_SECONDS)
    lock.__enter__.assert_called_once()
    teardown.assert_called_once_with(handle, True, False)


def test_exact_sdk_submits_one_authenticated_post(monkeypatch):
    prepare = mock.Mock(return_value=('http://lab/down_exact', {
        'headers': {
            'X-Skypilot-Request-ID': 'request'
        }
    }))
    post = mock.Mock(return_value=mock.sentinel.response)
    receipt = mock.Mock(return_value=mock.sentinel.receipt)
    monkeypatch.setattr(common, '_prepare_authenticated_request_params',
                        prepare)
    monkeypatch.setattr(common, 'get_request_id', receipt)
    monkeypatch.setattr(rest, 'request_without_retry', post)

    result = inspect.unwrap(sdk.down_exact)(cluster_name='worker',
                                            expected_cluster_hash='expected')

    assert result is mock.sentinel.receipt
    prepare.assert_called_once()
    args, kwargs = prepare.call_args
    assert args == ('/down_exact',)
    assert kwargs['json']['cluster_name'] == 'worker'
    assert kwargs['json']['expected_cluster_hash'] == 'expected'
    assert not kwargs['allow_redirects']
    post.assert_called_once_with('POST',
                                 'http://lab/down_exact',
                                 headers={'X-Skypilot-Request-ID': 'request'})
    receipt.assert_called_once_with(mock.sentinel.response)


@pytest.mark.parametrize('name', ['../worker', '/worker', 'worker/child'])
def test_exact_cluster_name_cannot_escape_lock_namespace(name):
    with pytest.raises(ValueError, match='Invalid cluster name'):
        core.down_exact(name, 'expected')
