"""Verify that exact native pool shutdown cannot tear down other work."""
import os

import pytest

from sky import exceptions
from sky.serve import constants
from sky.serve import pool_shutdown
from sky.serve import serve_state


@pytest.fixture(name='idle_pool')
def _idle_pool(tmp_path, monkeypatch):
    record = dict(pool=True,
                  hash='test-hash',
                  version=1,
                  user_hash='test-owner',
                  controller_pid=os.getpid(),
                  status=serve_state.ServiceStatus.READY)
    jobs = []
    monkeypatch.setattr(constants, 'EXACT_POOL_SHUTDOWN_PATH',
                        str(tmp_path / 'intent-{}'))
    monkeypatch.setattr(pool_shutdown.serve_utils, 'get_service_filelock_path',
                        lambda name: str(tmp_path / f'{name}.lock'))
    monkeypatch.setattr(pool_shutdown.serve_utils, 'is_consolidation_mode',
                        lambda **kwargs: True)
    monkeypatch.setattr(pool_shutdown.common_utils, 'get_user_hash',
                        lambda: 'test-owner')
    monkeypatch.setattr(serve_state, 'get_service_from_name', lambda _: record)
    monkeypatch.setattr(serve_state, 'get_service_hash',
                        lambda _: record['hash'])
    monkeypatch.setattr(pool_shutdown.managed_job_state,
                        'get_nonterminal_job_ids_by_pool', lambda _: jobs)
    monkeypatch.setattr(serve_state, 'set_service_status_and_active_versions',
                        lambda _, status: record.update(status=status))
    return record, jobs


def test_exact_shutdown_requires_controller_recheck(idle_pool):
    record, _ = idle_pool
    pool_shutdown.schedule('pool', 'test-hash', 1)
    assert pool_shutdown.pending('pool', record)
    assert record['status'] is serve_state.ServiceStatus.READY
    assert pool_shutdown.accept('pool')
    assert record['status'] is serve_state.ServiceStatus.SHUTTING_DOWN
    # The guard survives a late status write until this incarnation disappears.
    record['status'] = serve_state.ServiceStatus.READY
    assert pool_shutdown.pending('pool', record)


@pytest.mark.parametrize('change', [
    {
        'hash': 'successor'
    },
    {
        'version': 2
    },
    {
        'user_hash': 'another-user'
    },
    {
        'pool': False
    },
])
def test_exact_shutdown_rejects_changed_identity(idle_pool, change):
    record, _ = idle_pool
    pool_shutdown.schedule('pool', 'test-hash', 1)
    record.update(change)
    with pytest.raises(exceptions.StaleResourceIncarnationError):
        pool_shutdown.schedule('pool', 'test-hash', 1)
    assert not pool_shutdown.pending('pool', record)
    assert not pool_shutdown.accept('pool')
    assert record['status'] is serve_state.ServiceStatus.READY


def test_exact_shutdown_preserves_work_and_another_controller(idle_pool):
    record, jobs = idle_pool
    jobs.append(123)
    with pytest.raises(RuntimeError, match='nonterminal'):
        pool_shutdown.schedule('pool', 'test-hash', 1)
    assert not pool_shutdown.pending('pool', record)
    jobs.clear()
    pool_shutdown.schedule('pool', 'test-hash', 1)
    jobs.append(124)
    assert not pool_shutdown.accept('pool')
    jobs.clear()
    record['controller_pid'] += 1
    assert not pool_shutdown.accept('pool')
    assert record['status'] is serve_state.ServiceStatus.READY
