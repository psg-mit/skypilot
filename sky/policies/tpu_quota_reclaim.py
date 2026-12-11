"""Reclaiming borrowed queued-resource requests for the TPU quota policy.

A user over their queued-resource share in a zone holds requests borrowed from
the users within theirs. When a user within their share finds the zone full,
``reclaim`` tears down enough of the borrowers' clusters to make room: their
waiting requests first, then their running ones, most-over-share user first.

A cluster goes down through a ``sky.down`` request of its own, the path
SkyPilot already uses for it. The GCP provisioner tears a queued-resource
cluster down only from inside a request for that very cluster (its durable
wait journal checks the cluster's hash against the request's), so a teardown
run inside the waiting user's launch request would be refused:

- a pool worker through its pool's controller (``/controller/terminate_replica``),
  which then launches a replacement whose launch the policy parks behind the
  users within their share;
- a managed job's cluster through ``sky.client.sdk.down``, as the pool
  controller tears its workers down; the jobs controller treats the lost
  cluster as a preemption and relaunches it, and the policy parks that
  launch the same way;
- any other cluster, such as one from ``sky launch``, through the same
  ``sky.down``. Nothing relaunches it: its owner launches it again, and the
  policy parks that launch like any other.

A reclaim is recorded in ``RECLAIMS_FILE`` until its cluster's requests leave
the zone, or ``RECLAIM_TIMEOUT_SECONDS`` pass, so the waiter's retries do not
reclaim the same capacity twice. Every call runs under the policy's admission
lock, which serializes the file's readers and writers.
"""
import dataclasses
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from sky import sky_logging
from sky.utils import common_utils

logger = sky_logging.init_logger(__name__)

RECLAIMS_FILE = '~/.sky/tpu_quota_reclaims.json'
RECLAIM_TIMEOUT_SECONDS = 30 * 60
# GCP's states of a request that holds a running TPU. Every other state is a
# request still waiting for capacity (or being torn down).
ACTIVE_STATES = ('ACTIVE',)

KIND_POOL_WORKER = 'pool-worker'
KIND_JOB_CLUSTER = 'job-cluster'
KIND_CLUSTER = 'cluster'


@dataclasses.dataclass
class Holding:
    """A cluster's queued-resource requests in a zone."""
    user: str
    cluster: str
    name_on_cloud: str
    states: List[str]

    @property
    def active(self) -> bool:
        return any(state in ACTIVE_STATES for state in self.states)


@dataclasses.dataclass
class Victim:
    holding: Holding
    kind: str
    # The pool and the worker's replica id, for a pool worker.
    pool: Optional[str] = None
    replica_id: Optional[int] = None


def _reclaims_path() -> str:
    return os.path.expanduser(RECLAIMS_FILE)


def load_reclaims() -> Dict[str, Dict[str, Any]]:
    path = _reclaims_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            value = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning(f'Ignoring unreadable TPU reclaim record {path}: {e}')
        return {}
    return value if isinstance(value, dict) else {}


def save_reclaims(reclaims: Dict[str, Dict[str, Any]]) -> None:
    path = _reclaims_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    common_utils.atomic_write_text(path, json.dumps(reclaims), mode=0o600)


def in_flight(zone: str, holdings: List[Holding],
              now: float) -> Dict[str, Dict[str, Any]]:
    """The reclaims in a zone whose cluster still holds requests there.

    Prunes, and saves, the reclaims that finished (the cluster's requests left
    the zone) or timed out.
    """
    reclaims = load_reclaims()
    present = {h.cluster: h for h in holdings}
    kept: Dict[str, Dict[str, Any]] = {}
    for cluster, entry in reclaims.items():
        if entry.get('zone') != zone:
            kept[cluster] = entry
            continue
        if cluster not in present:
            continue
        if now - float(entry.get('started_at', 0)) > RECLAIM_TIMEOUT_SECONDS:
            logger.warning(f'Reclaim of {cluster} in {zone} timed out; it may '
                           'be reclaimed again.')
            continue
        kept[cluster] = entry
    if kept != reclaims:
        save_reclaims(kept)
    return {c: e for c, e in kept.items() if e.get('zone') == zone}


def choose_victims(
        holdings: List[Holding], by_user: Dict[str, int],
        share_of: Callable[[str], Optional[int]], needed: int,
        exclude_user: str, exclude_clusters: List[str],
        classify: Callable[[Holding], Optional[Victim]]) -> List[Victim]:
    """Borrowed requests to reclaim, at least ``needed`` of them if possible.

    Only a user over their share gives up requests, and never below their
    share. The most-over-share user gives first; within a user, a waiting
    request goes before a running one. A holding that ``classify`` cannot
    reclaim is skipped.
    """
    excess = {}
    for user, count in by_user.items():
        share = share_of(user)
        if user != exclude_user and share is not None and count > share:
            excess[user] = count - share
    candidates = [
        h for h in holdings
        if h.user in excess and h.cluster not in exclude_clusters
    ]
    candidates.sort(key=lambda h: (-excess[h.user], h.active, h.cluster))
    victims: List[Victim] = []
    freed = 0
    for holding in candidates:
        if freed >= needed:
            break
        if excess[holding.user] < len(holding.states):
            continue
        victim = classify(holding)
        if victim is None:
            continue
        victims.append(victim)
        excess[holding.user] -= len(holding.states)
        freed += len(holding.states)
    return victims


def _pool_workers() -> Dict[str, Tuple[str, int]]:
    """Cluster name -> (pool, replica id) of every pool worker."""
    # pylint: disable=import-outside-toplevel
    from sky.serve import serve_state
    workers: Dict[str, Tuple[str, int]] = {}
    for service in serve_state.get_services():
        if not service.get('pool'):
            continue
        name = service['name']
        for info in serve_state.get_replica_infos(name):
            workers[info.cluster_name] = (name, info.replica_id)
    return workers


def classifier(
        job_records: List[Dict[str,
                               Any]]) -> Callable[[Holding], Optional[Victim]]:
    """Classifies a holding as a pool worker, a managed job's cluster or
    any other cluster; every holding is reclaimable."""
    job_clusters = {
        str(record.get('current_cluster_name'))
        for record in job_records
        if record.get('current_cluster_name') and not record.get('pool')
    }
    workers: Optional[Dict[str, Tuple[str, int]]] = None

    def classify(holding: Holding) -> Optional[Victim]:
        nonlocal workers
        if workers is None:
            try:
                workers = _pool_workers()
            except Exception as e:  # pylint: disable=broad-except
                logger.warning('Failed to read the pool workers for a TPU '
                               f'reclaim: {common_utils.format_exception(e)}')
                workers = {}
        if holding.cluster in workers:
            pool, replica_id = workers[holding.cluster]
            return Victim(holding, KIND_POOL_WORKER, pool, replica_id)
        if holding.cluster in job_clusters:
            return Victim(holding, KIND_JOB_CLUSTER)
        return Victim(holding, KIND_CLUSTER)

    return classify


def _terminate_pool_worker(pool: str, replica_id: int) -> None:
    # pylint: disable=import-outside-toplevel
    from sky.serve import serve_state
    from sky.serve import serve_utils
    service = serve_state.get_service_from_name(pool)
    if service is None:
        raise ValueError(f'Pool {pool!r} does not exist.')
    response = serve_utils._post_to_controller_with_retry(  # pylint: disable=protected-access
        pool,
        service['controller_port'],
        '/controller/terminate_replica',
        json={
            'replica_id': replica_id,
            'purge': False
        })
    if response.status_code != 200:
        raise RuntimeError(f'The controller of pool {pool!r} refused to '
                           f'terminate worker {replica_id}: {response.text}')


def _terminate_cluster(cluster: str) -> None:
    """Submits a ``sky.down`` request for the cluster and waits on it in a
    background thread, so the waiting request neither holds the admission
    lock nor its executor slot while the teardown runs."""
    # pylint: disable=import-outside-toplevel
    from sky.client import sdk

    def run() -> None:
        try:
            request_id = sdk.down(cluster)
            sdk.stream_and_get(request_id)
            logger.info(f'Reclaimed cluster {cluster} is down.')
        except ValueError:
            logger.info(f'Reclaimed cluster {cluster} was already down.')
        except Exception as e:  # pylint: disable=broad-except
            logger.warning(f'Failed to tear down cluster {cluster} for a TPU '
                           f'reclaim: {common_utils.format_exception(e)}')

    threading.Thread(target=run, name=f'tpu-reclaim-{cluster}',
                     daemon=False).start()


def terminate(victim: Victim) -> None:
    """Starts tearing down a victim's cluster through its native path."""
    if victim.kind == KIND_POOL_WORKER:
        assert victim.pool is not None and victim.replica_id is not None
        _terminate_pool_worker(victim.pool, victim.replica_id)
    else:
        _terminate_cluster(victim.holding.cluster)


def reclaim(zone: str, needed: int, holdings: List[Holding],
            by_user: Dict[str, int], share_of: Callable[[str], Optional[int]],
            for_user: str, job_records: List[Dict[str, Any]]) -> int:
    """Reclaims ``needed`` requests in a zone for ``for_user``.

    Counts the reclaims already in flight first, and starts only what they
    do not cover. Returns the requests now being reclaimed, in flight or new.
    """
    now = time.time()
    pending = in_flight(zone, holdings, now)
    pending_count = sum(int(e.get('count', 0)) for e in pending.values())
    if pending_count >= needed:
        return pending_count
    victims = choose_victims(holdings, by_user, share_of,
                             needed - pending_count, for_user, list(pending),
                             classifier(job_records))
    reclaims = load_reclaims()
    started = 0
    for victim in victims:
        holding = victim.holding
        try:
            terminate(victim)
        except Exception as e:  # pylint: disable=broad-except
            logger.warning(f'Failed to reclaim {holding.cluster} in {zone}: '
                           f'{common_utils.format_exception(e)}')
            continue
        logger.info(f'Reclaiming {len(holding.states)} queued-resource '
                    f'request(s) of {holding.user} in {zone} ({victim.kind} '
                    f'{holding.cluster}, '
                    f'{"running" if holding.active else "waiting"}) for '
                    f'{for_user}.')
        reclaims[holding.cluster] = {
            'zone': zone,
            'user': holding.user,
            'for_user': for_user,
            'kind': victim.kind,
            'count': len(holding.states),
            'started_at': now,
        }
        started += len(holding.states)
    if started:
        save_reclaims(reclaims)
    return pending_count + started
