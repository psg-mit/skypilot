"""SQLite write-lock contention: the lock wait and the per-request user write."""
# pylint: disable=redefined-outer-name
from types import SimpleNamespace
from unittest import mock

import pytest

from sky import global_user_state
from sky import models
from sky.utils.db import db_utils


@pytest.fixture
def sqlite_session():
    with mock.patch.object(global_user_state._db_manager, '_engine') as engine:  # pylint: disable=protected-access
        engine.dialect.name = 'sqlite'
        with mock.patch('sky.global_user_state.orm.Session') as session_cls:
            session = mock.Mock()
            session_cls.return_value.__enter__.return_value = session
            yield session


def _row(**overrides):
    row = dict(id='u1',
               name='alice',
               password=None,
               created_at=100,
               type='legacy',
               preferred_workspace=None)
    row.update(overrides)
    return SimpleNamespace(**row)


def test_unchanged_user_takes_no_write_lock(sqlite_session):
    """Every request records its user; an unchanged row is not rewritten."""
    sqlite_session.query.return_value.filter_by.return_value.first.return_value = (
        _row())
    inserted, user = global_user_state.add_or_update_user(models.User(
        id='u1', name='alice'),
                                                          return_user=True)
    assert inserted is False
    assert (user.id, user.name, user.created_at) == ('u1', 'alice', 100)
    sqlite_session.execute.assert_not_called()
    sqlite_session.commit.assert_not_called()
    assert global_user_state.add_or_update_user(
        models.User(id='u1', name='alice')) is False
    sqlite_session.execute.assert_not_called()


@pytest.mark.parametrize(
    'row, user',
    [
        (None, models.User(id='u1', name='alice')),  # new user
        (_row(), models.User(id='u1', name='alice2')),  # renamed
        (_row(), models.User(id='u1', name='alice', password='h')),
        (_row(), models.User(id='u1', name='alice', user_type='sa')),
    ])
def test_new_or_changed_user_is_written(sqlite_session, row, user):
    sqlite_session.query.return_value.filter_by.return_value.first.return_value = (
        row)
    sqlite_session.execute.return_value.rowcount = 1 if row is None else 0
    global_user_state.add_or_update_user(user)
    assert sqlite_session.execute.called
    sqlite_session.commit.assert_called_once()


def test_sqlite_engine_waits_for_the_write_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(db_utils.runtime_utils, 'get_runtime_dir_path',
                        lambda p: str(tmp_path / p.replace('/', '_')))
    monkeypatch.setattr(db_utils, '_sqlite_engine_cache', {})
    engine = db_utils.get_engine('locktest')
    with engine.connect() as conn:
        busy_ms = conn.exec_driver_sql('pragma busy_timeout').scalar()
    assert busy_ms == db_utils.SQLITE_LOCK_TIMEOUT_SECONDS * 1000 == 30000
