"""Incarnation-fenced shutdown for consolidated job pools."""
import dataclasses
import json
import os
import pathlib
import re
from typing import Mapping, Optional

import filelock

from sky import exceptions
from sky.jobs import state as managed_job_state
from sky.serve import constants
from sky.serve import serve_state
from sky.serve import serve_utils
from sky.utils import common_utils


@dataclasses.dataclass(frozen=True)
class ShutdownIntent:
    pool_hash: str
    version: int
    user_hash: str

    def matches(self, record: Mapping) -> bool:
        return (record['pool'] and record['hash'] == self.pool_hash and
                record['version'] == self.version and
                record['user_hash'] == self.user_hash)


def _intent_path(pool_name: str) -> pathlib.Path:
    if re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', pool_name) is None:
        raise ValueError(f'Invalid pool name: {pool_name!r}')
    return pathlib.Path(
        constants.EXACT_POOL_SHUTDOWN_PATH.format(pool_name)).expanduser()


def _read_intent(path: pathlib.Path) -> Optional[ShutdownIntent]:
    try:
        return ShutdownIntent(**json.loads(path.read_text(encoding='utf-8')))
    except FileNotFoundError:
        return None


def pending(pool_name: str, record: Mapping) -> bool:
    """Called under the same lock used to publish the initial job rows."""
    intent = _read_intent(_intent_path(pool_name))
    return intent is not None and intent.matches(record)


def schedule(pool_name: str, expected_pool_hash: str,
             expected_pool_version: int) -> None:
    """Write a non-purging shutdown intent for this exact idle pool."""
    path = _intent_path(pool_name)
    if not serve_utils.is_consolidation_mode(pool=True):
        raise RuntimeError(
            'Exact pool shutdown requires a consolidated server.')
    intent = ShutdownIntent(expected_pool_hash, expected_pool_version,
                            common_utils.get_user_hash())
    if serve_state.get_service_hash(pool_name) != expected_pool_hash:
        raise exceptions.StaleResourceIncarnationError(
            f'Pool {pool_name!r} no longer matches the audited identity.')
    with filelock.FileLock(serve_utils.get_service_filelock_path(pool_name)):
        record = serve_state.get_service_from_name(pool_name)
        if record is None or not intent.matches(record):
            raise exceptions.StaleResourceIncarnationError(
                f'Pool {pool_name!r} no longer matches the audited identity.')
        if managed_job_state.get_nonterminal_job_ids_by_pool(pool_name):
            raise RuntimeError(f'Pool {pool_name!r} has nonterminal jobs.')
        if _read_intent(path) == intent:
            return
        if record['status'] in serve_state.ServiceStatus.terminal_statuses():
            raise RuntimeError(f'Pool {pool_name!r} is not accepting teardown.')
        path.parent.mkdir(parents=True, exist_ok=True)
        common_utils.atomic_write_text(str(path),
                                       json.dumps(dataclasses.asdict(intent)),
                                       mode=0o600)


def accept(pool_name: str) -> bool:
    """Recheck the exact idle pool under the native scheduling lock."""
    path = _intent_path(pool_name)
    if not path.exists():
        return False
    with filelock.FileLock(serve_utils.get_service_filelock_path(pool_name)):
        intent = _read_intent(path)
        record = serve_state.get_service_from_name(pool_name)
        if (intent is None or record is None or
                record['controller_pid'] != os.getpid() or
                not intent.matches(record) or record['status']
                in serve_state.ServiceStatus.terminal_statuses() or
                managed_job_state.get_nonterminal_job_ids_by_pool(pool_name)):
            return False
        # Keep the immutable intent as an admission fence. Some controller
        # status writers can still publish after this transition. A successor
        # pool with the same name has a different hash and ignores this intent.
        serve_state.set_service_status_and_active_versions(
            pool_name, serve_state.ServiceStatus.SHUTTING_DOWN)
        return True
