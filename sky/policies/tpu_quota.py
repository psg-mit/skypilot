"""Per-user TPU quota with borrowing, enforced as an admin policy.

Every user gets a share of each TPU family. A launch that would exceed the
user's share is still admitted while the lab-wide pool has room, so idle
shares are borrowed instead of wasted. A launch that fits neither the share
nor the pool is parked: the request stays queued on the API server and is
re-checked every ``RETRY_WAIT_SECONDS`` until it fits or is cancelled.

The limits live in a YAML file that is re-read on every request, so editing
the file changes the quota without restarting the API server:

.. code-block:: yaml

    # ~/.sky/tpu_quota.yaml (or $SKYPILOT_TPU_QUOTA_FILE)
    unit: chips          # or slices
    pool:                # lab-wide limits per TPU family
      v5p: 48            # on-demand v5p
      v5p-spot: 96       # spot v5p
      v6e: 32            # v6e, spot and on-demand together
    per_user:
      default: {v5p: 16, v5p-spot: 32, v6e: 8}
      alice: {v5p: 32}   # overrides for one user, by SkyPilot user name
    queued_resources:    # TPU API queued-resource requests per zone
      default: 50
      europe-west4-a: 200
    per_user_queued_resources:  # each user's share of them per zone
      default: {default: 12, europe-west4-a: 50}
      alice: {default: 25}
    reclaim_queued_resources: true  # take borrowed requests back

Families are the version token of the accelerator name: ``tpu-v5p-8`` is
``v5p``, ``tpu-v5litepod-4`` is ``v5litepod``, ``tpu-v6e-8`` is ``v6e``.
A multi-host slice of the Compute Engine API is ``tpu-v5p-8`` on each of its
``num_nodes`` hosts, so with ``unit: slices`` it counts one slice per host;
with ``unit: chips`` it counts its chips like any other slice.
A family missing from ``pool`` is not governed. A family in ``pool`` but
missing from a user's limits and from ``default`` is limited by the pool only.

Spot and on-demand capacity are separate GCP quotas, so a family can carry a
second key with the ``-spot`` suffix. When ``<family>-spot`` is in ``pool``,
spot slices of that family count against it and on-demand slices against
``<family>``; when it is not, spot and on-demand slices both count against
``<family>``. A ``-spot`` key resolves through ``per_user`` the same way as a
family.

``queued_resources`` caps the TPU API queued-resource requests per zone.
GCP limits every request in a zone, waiting or active, spot or on-demand, so
the usage is read from the TPU API's own list of the zone's requests rather
than from SkyPilot's state, and it includes requests that no live cluster
owns. ``default`` applies to a zone with no key of its own; a zone with
neither is not governed. Only a launch whose resources set
``accelerator_args.gcp_queued_resource`` requests one, one per node. A launch
names its zone, or a region whose TPU zones the catalog lists; it is parked
only when every candidate zone is full, and a launch with no zone or region,
or with several candidate resources, is not gated by this cap.

``per_user_queued_resources`` gives each user a share of a zone's
queued-resource requests. A user's share of a zone is, in order, their own
entry's zone key, their own entry's ``default``, the ``default`` entry's zone
key, and the ``default`` entry's ``default``; a user with none of these has
only the zone's cap. As with the TPU shares, a user over their share still
gets a request while the zone has room (borrowing), and yields to users
within their share who wait for the same zone. A request counts against the
user who owns the cluster named by its nodes' cluster-name label; a request
that no live cluster owns counts against the zone only.

GCP counts an active request for as long as its TPU runs, so a borrowed
request would not come back on its own. With ``reclaim_queued_resources``, a
user within their share who finds the zone full gets the borrowed requests
back: ``reclaim_queued`` tears down borrowers' clusters,
waiting requests before running ones. A pool worker or a managed job's
cluster is relaunched by SkyPilot into a launch that this policy parks until
the zone has room; any other cluster is relaunched by its owner, and parked
the same way.

Usage is counted from the clusters of all users that are UP or INIT,
including the clusters that the jobs and serve controllers launch (managed job
clusters, pool workers, service replicas), and from the managed jobs of all
users that are not finished and have no cluster yet. A managed job that runs
on a pool holds no TPU of its own and is not counted: the pool's workers are.
The accounting is by accelerator name, so TPUs of the TPU API and of the
Compute Engine API count the same way.

Gated requests are ``sky launch``, ``sky jobs launch`` and the worker and
replica launches that the pool and serve controllers send to the API server.
Queued-resource requests are gated where they are created: at ``sky launch``,
at a pool worker or service replica launch, and at a jobs controller's launch
of a job's cluster, which also gates a job that comes back after a reclaim
or a preemption.
A managed-job request targeting a pool needs no additional allocation and is
not gated: its pool workers remain gated when they launch. This exemption uses
the server's typed request receipt, not task metadata supplied by a client.
A pool worker that does not fit is parked like any other launch, so a pool
scales up only into free quota and releases it when it scales down.
``sky jobs pool apply`` and ``sky serve up`` are rejected only when a single
worker could never fit the pool.

The pool is a hard cap. Shares decide who goes first when the pool is full:
a parked request from a user within their share is admitted before a request
that would take its user over their share, so borrowed capacity flows back as
soon as it frees up. Only admission is enforced: nobody is preempted to
reclaim a share.

Admission is serialized across the executor workers with a distributed lock,
and an admitted request records its demand on its own request row until its
cluster or managed job shows up in the state above. Concurrent requests
therefore see each other's demand and cannot jointly exceed the pool.
"""
import ast
import dataclasses
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, NoReturn, Optional, Set, Tuple

from sky import admin_policy
from sky import exceptions
from sky import sky_logging
from sky.backends import backend_utils
from sky.jobs import constants as managed_job_constants
from sky.jobs import state as managed_job_state
from sky.jobs import utils as managed_job_utils
from sky.jobs.server import core as managed_jobs_core
from sky.server import constants as server_constants
from sky.server.requests import payloads
from sky.server.requests import request_names
from sky.server.requests import requests as api_requests
from sky.utils import common
from sky.utils import common_utils
from sky.utils import locks
from sky.utils import status_lib
from sky.utils import ux_utils
from sky.utils import yaml_utils

logger = sky_logging.init_logger(__name__)

DEFAULT_QUOTA_FILE = '~/.sky/tpu_quota.yaml'
QUOTA_FILE_ENV_VAR = 'SKYPILOT_TPU_QUOTA_FILE'
RETRY_WAIT_SECONDS = 60
ADMISSION_LOCK_ID = 'tpu_quota_admission'
ADMISSION_LOCK_TIMEOUT_SECONDS = 30

UNIT_CHIPS = 'chips'
UNIT_SLICES = 'slices'
SPOT_SUFFIX = '-spot'
DEFAULT_ZONE_KEY = 'default'
# The label that ties a queued resource's node to its cluster on the cloud.
_CLUSTER_NAME_LABEL = 'ray-cluster-name'

_GATED_REQUESTS = (
    request_names.AdminPolicyRequestName.CLUSTER_LAUNCH,
    request_names.AdminPolicyRequestName.JOBS_LAUNCH,
    request_names.AdminPolicyRequestName.SERVE_LAUNCH_REPLICA,
)
# Requests gated on queued resources: the launches that create a cluster and
# so its requests, including a jobs controller's launch of a job's cluster,
# which is how a reclaimed or preempted job comes back. A job's submission
# creates no request of its own, so it is not among them.
_QUEUED_GATED_REQUESTS = (
    request_names.AdminPolicyRequestName.CLUSTER_LAUNCH,
    request_names.AdminPolicyRequestName.JOBS_LAUNCH_CLUSTER,
    request_names.AdminPolicyRequestName.SERVE_LAUNCH_REPLICA,
)
# Requests that define a pool or a service. Their workers are gated one by
# one when the controller launches them, so only a worker that could never
# fit is rejected here.
_WORKER_DEFINING_REQUESTS = (
    request_names.AdminPolicyRequestName.SERVE_UP,
    request_names.AdminPolicyRequestName.SERVE_UPDATE,
)
# Names under which the gated requests are stored in the request database.
# Worker and replica launches are stored as cluster launches.
# The executor stores a request's name with the 'sky.' prefix
# (`executor.prepare_request`), so a filter on the bare names matches none.
_GATED_REQUEST_DB_NAMES = (
    server_constants.REQUEST_NAME_PREFIX +
    request_names.RequestName.CLUSTER_LAUNCH.value,
    server_constants.REQUEST_NAME_PREFIX +
    request_names.RequestName.JOBS_LAUNCH.value,
)
_CLUSTER_LAUNCH_DB_NAME = _GATED_REQUEST_DB_NAMES[0]
# TPU families whose accelerator name counts TensorCores, two per chip.
_CORE_COUNTED_FAMILIES = ('v2', 'v3', 'v4', 'v5p')
_TPU_NAME_RE = re.compile(r'^tpu-([a-z0-9]+)-(\d+)$')
# Accelerator demands inside a managed job's resources string, which looks
# like '1x[tpu-v5p-8:1][Spot]'.
_JOB_RESOURCES_RE = re.compile(r'^(\d+)x\[(.*?)\]')
_ACC_DEMAND_RE = re.compile(r'(tpu-[a-z0-9]+-\d+):(\d+)')
# A parked request's reason starts with this marker, so that other requests
# can see which family it waits for and whether it is within its share. The
# executor keeps the first 200 characters of the reason in the status message.
_WAITING_MARKER_RE = re.compile(r'\[tpu-quota (\S+) (under|over)-share\]')
# An admitted request's status message starts with this marker, followed by
# the JSON reservation (see ``_record_admission``). The executor clears the
# status message when a request starts running, so a request that is still
# waiting for the admission lock carries no reservation.
_ADMITTED_MARKER = '[tpu-quota admitted]'

Usage = Dict[str, int]
# The candidate zones of a launch and the queued-resource requests it makes.
QueuedDemand = Tuple[List[str], int]


@dataclasses.dataclass
class Quota:
    """The limits read from the quota file."""
    unit: str
    pool: Dict[str, int]
    per_user: Dict[str, Dict[str, int]]
    queued_resources: Dict[str, int] = dataclasses.field(default_factory=dict)
    per_user_queued_resources: Dict[str, Dict[str, int]] = dataclasses.field(
        default_factory=dict)
    reclaim_queued_resources: bool = False

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'Quota':
        unit = config.get('unit', UNIT_CHIPS)
        if unit not in (UNIT_CHIPS, UNIT_SLICES):
            raise ValueError(f'unit must be {UNIT_CHIPS!r} or {UNIT_SLICES!r}, '
                             f'got {unit!r}.')
        pool = {str(k): int(v) for k, v in (config.get('pool') or {}).items()}
        per_user = {
            str(user): {str(k): int(v) for k, v in (limits or {}).items()}
            for user, limits in (config.get('per_user') or {}).items()
        }
        queued = {
            str(k): int(v)
            for k, v in (config.get('queued_resources') or {}).items()
        }
        per_user_queued = {
            str(user): {str(k): int(v) for k, v in (limits or {}).items()}
            for user, limits in (
                config.get('per_user_queued_resources') or {}).items()
        }
        reclaim = config.get('reclaim_queued_resources', False)
        if not isinstance(reclaim, bool):
            raise ValueError('reclaim_queued_resources must be true or false, '
                             f'got {reclaim!r}.')
        return cls(unit=unit,
                   pool=pool,
                   per_user=per_user,
                   queued_resources=queued,
                   per_user_queued_resources=per_user_queued,
                   reclaim_queued_resources=reclaim)

    def user_limit(self, user: str, key: str) -> int:
        """The user's share of a quota key, falling back to default and pool."""
        for limits in (self.per_user.get(user), self.per_user.get('default')):
            if limits is not None and key in limits:
                return limits[key]
        return self.pool[key]

    def governing_key(self, key: str) -> Optional[str]:
        """The pool key that a usage key counts against, or None.

        ``key`` is a family for on-demand usage and ``<family>-spot`` for spot
        usage. Spot usage falls back to the family when the pool has no
        ``-spot`` key for it.
        """
        if key in self.pool:
            return key
        if key.endswith(SPOT_SUFFIX):
            family = key[:-len(SPOT_SUFFIX)]
            if family in self.pool:
                return family
        return None

    def fold(self, usage: Usage) -> Usage:
        """Usage per pool key, dropping the keys that are not governed."""
        folded: Usage = {}
        for key, amount in usage.items():
            governing = self.governing_key(key)
            if governing is not None:
                folded[governing] = folded.get(governing, 0) + amount
        return folded

    def queued_limit(self, zone: str) -> Optional[int]:
        """The zone's cap on queued-resource requests, or None if ungoverned."""
        if zone in self.queued_resources:
            return self.queued_resources[zone]
        return self.queued_resources.get(DEFAULT_ZONE_KEY)

    def queued_user_limit(self, user: str, zone: str) -> Optional[int]:
        """The user's share of queued-resource requests in a zone, or None."""
        for limits in (self.per_user_queued_resources.get(user),
                       self.per_user_queued_resources.get('default')):
            if limits is None:
                continue
            for key in (zone, DEFAULT_ZONE_KEY):
                if key in limits:
                    return limits[key]
        return None

    @property
    def governs_queued_resources(self) -> bool:
        return bool(self.queued_resources or self.per_user_queued_resources)


def quota_file_path() -> str:
    return os.path.expanduser(
        os.environ.get(QUOTA_FILE_ENV_VAR, DEFAULT_QUOTA_FILE))


def load_quota(path: Optional[str] = None) -> Optional[Quota]:
    """Reads the quota file. Returns None when it is missing or malformed.

    A missing or malformed file disables the quota rather than blocking every
    launch, and logs a warning on the API server.
    """
    path = path or quota_file_path()
    if not os.path.exists(path):
        logger.warning(f'TPU quota file {path} does not exist; '
                       'admitting all requests.')
        return None
    try:
        config = yaml_utils.read_yaml(path)
        return Quota.from_dict(config or {})
    except Exception as e:  # pylint: disable=broad-except
        logger.warning(f'Failed to read TPU quota file {path}: {e}; '
                       'admitting all requests.')
        return None


def tpu_family(acc_name: str) -> Optional[str]:
    """'tpu-v5p-8' -> 'v5p'. None for anything that is not a TPU slice."""
    match = _TPU_NAME_RE.match(acc_name)
    if match is None:
        return None
    return match.group(1)


def tpu_amount(acc_name: str, unit: str) -> int:
    """The number of chips (or slices) in one accelerator of this name."""
    if unit == UNIT_SLICES:
        return 1
    match = _TPU_NAME_RE.match(acc_name)
    assert match is not None, acc_name
    family, size = match.group(1), int(match.group(2))
    if family in _CORE_COUNTED_FAMILIES:
        return max(1, size // 2)
    return size


def usage_key(family: str, use_spot: bool) -> str:
    """'v4', True -> 'v4-spot'; on-demand usage is keyed by the family."""
    return f'{family}{SPOT_SUFFIX}' if use_spot else family


def _add_accelerators(usage: Usage,
                      accelerators: Dict[str, Any],
                      num_nodes: int,
                      unit: str,
                      use_spot: bool = False) -> None:
    for acc_name, count in accelerators.items():
        family = tpu_family(str(acc_name))
        if family is None:
            continue
        amount = tpu_amount(str(acc_name), unit) * int(count) * num_nodes
        key = usage_key(family, use_spot)
        usage[key] = usage.get(key, 0) + amount


def task_demand(task: Any, unit: str) -> Usage:
    """The TPU demand of a task, per usage key (see ``usage_key``).

    With several candidate resources (``any_of`` or ``ordered``) the policy
    runs before the optimizer picks one, so the largest candidate counts.
    """
    demand: Usage = {}
    for resources in task.resources:
        candidate: Usage = {}
        if resources.accelerators:
            _add_accelerators(candidate, resources.accelerators, task.num_nodes,
                              unit, resources.use_spot is True)
        for key, amount in candidate.items():
            demand[key] = max(demand.get(key, 0), amount)
    return demand


def _resource_zones(resources: Any) -> List[str]:
    """The zones a TPU launch of these resources can land in.

    The named zone, or the zones of the named region that offer the
    accelerator according to the catalog. Empty when neither is named.
    """
    if resources.zone is not None:
        return [resources.zone]
    if resources.region is None or not resources.accelerators:
        return []
    acc_name, acc_count = next(iter(resources.accelerators.items()))
    # pylint: disable=import-outside-toplevel
    from sky import catalog
    regions = catalog.get_region_zones_for_accelerators(
        str(acc_name), int(acc_count), resources.use_spot is True, clouds='gcp')
    return sorted({
        zone.name for region in regions if region.name == resources.region
        for zone in (region.zones or [])
    })


def task_queued_demand(task: Any) -> Optional[QueuedDemand]:
    """The candidate zones and the queued-resource requests of a task.

    None unless the task has exactly one candidate resources that requests
    a queued resource and names a zone or a region with TPU zones.
    """
    if len(task.resources) != 1:
        return None
    resources = next(iter(task.resources))
    args = resources.accelerator_args or {}
    if not args.get('gcp_queued_resource'):
        return None
    zones = _resource_zones(resources)
    if not zones:
        return None
    return zones, task.num_nodes


def paused_error(message: str) -> exceptions.ExecutionPausedError:
    """The error that parks the request and retries it later."""
    logger.info(message)
    return exceptions.ExecutionPausedError(
        message,
        hint='Cancel the request with `sky api cancel` to stop waiting.',
        retry_wait_seconds=RETRY_WAIT_SECONDS)


def _is_pool_job_request(user_request: admin_policy.UserRequest) -> bool:
    """Identify a non-allocating pool job from its original API receipt.

    The jobs launch path keeps the requested pool and validates its binding;
    it cannot fall back to creating an independent worker. Missing context or
    mismatched receipts retain ordinary quota admission.
    """
    if (user_request.request_name !=
            request_names.AdminPolicyRequestName.JOBS_LAUNCH or
            user_request.user is None or
            not common_utils.is_in_request_context()):
        return False
    request = api_requests.get_request(common_utils.get_current_request_id())
    return (request is not None and request.name == 'sky.jobs.launch' and
            request.user_id == user_request.user.id and
            isinstance(request.request_body, payloads.JobsLaunchBody) and
            bool(request.request_body.pool))


def _cluster_records() -> List[Dict[str, Any]]:
    # Includes the clusters launched by the jobs and serve controllers.
    return backend_utils.get_clusters(refresh=common.StatusRefreshMode.NONE,
                                      all_users=True,
                                      _include_is_managed=True)


# The default queue fields leave out the job's owner and its cluster, which the
# policy needs to charge a job to its user and to match it to the cluster that
# `_cluster_records` already counts.
_JOB_FIELDS = list(managed_job_constants.DEFAULT_MANAGED_JOB_FIELDS) + [
    'user_name', 'current_cluster_name'
]


def _job_records() -> List[Dict[str, Any]]:
    """Unfinished managed jobs of all users.

    A jobs controller that does not exist or is stopped has no unfinished
    jobs. Any other failure parks the request, since admitting it without the
    jobs' usage could exceed the pool.
    """
    try:
        jobs, _, _, _, _ = managed_jobs_core.queue_v2(refresh=False,
                                                      skip_finished=True,
                                                      all_users=True,
                                                      fields=_JOB_FIELDS)
        return jobs
    except exceptions.ClusterNotUpError:
        return []
    except Exception as e:  # pylint: disable=broad-except
        raise paused_error('Failed to read the managed jobs for the TPU quota: '
                           f'{common_utils.format_exception(e)}') from e


def _job_cluster_name(record: Dict[str, Any]) -> Optional[str]:
    """The name of the cluster a managed job runs on, or None if unknown.

    The jobs controller records `current_cluster_name` only for a job on a pool
    worker; any other job's cluster is named from its task name and job id.
    """
    name = record.get('current_cluster_name')
    if name:
        return str(name)
    task_name = record.get('task_name')
    job_id = record.get('job_id')
    if task_name is None or job_id is None:
        return None
    return managed_job_utils.generate_managed_job_cluster_name(
        str(task_name), int(job_id))


def _cluster_use_spot(record: Dict[str, Any]) -> bool:
    handle = record.get('handle')
    launched = getattr(handle, 'launched_resources', None)
    if launched is not None:
        return getattr(launched, 'use_spot', False) is True
    return '[Spot]' in str(record.get('resources_str') or '')


def _cluster_accelerators(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    handle = record.get('handle')
    launched = getattr(handle, 'launched_resources', None)
    if launched is not None:
        return launched.accelerators
    accelerators = record.get('accelerators')
    if isinstance(accelerators, str):
        try:
            return ast.literal_eval(accelerators)
        except (ValueError, SyntaxError):
            return None
    return accelerators


def current_usage(unit: str) -> Tuple[Dict[str, Usage], Usage]:
    """TPU usage per user and in total, per usage key (see ``usage_key``).

    Counts the clusters of all users, the managed jobs of all users that have
    no cluster yet, and the reservations of admitted launch requests whose
    cluster or job is not visible yet.

    A cluster in INIT with no active launch request counts only if it still
    holds something: a queued-resource cluster only while GCP lists its
    request. A launch that failed and whose cleanup never completed leaves
    such a record behind for good, holding neither a TPU nor a request, and
    counting it would park every later launch of its family. A zone that
    cannot be listed counts its records, as does a cluster that requests no
    queued resource.
    """
    by_user: Dict[str, Usage] = {}
    total: Usage = {}
    visible_clusters: Set[str] = set()
    visible_jobs: Set[str] = set()

    def _account(user: Optional[str], accelerators: Dict[str, Any],
                 num_nodes: int, use_spot: bool) -> None:
        user_usage = by_user.setdefault(user or '', {})
        _add_accelerators(user_usage, accelerators, num_nodes, unit, use_spot)
        _add_accelerators(total, accelerators, num_nodes, unit, use_spot)

    launching = _active_launch_clusters()
    listed: Dict[str, Optional[Set[str]]] = {}

    def _holds_something(record: Dict[str, Any]) -> bool:
        handle = record.get('handle')
        launched = getattr(handle, 'launched_resources', None)
        args = getattr(launched, 'accelerator_args', None)
        zone = getattr(launched, 'zone', None)
        name_on_cloud = getattr(handle, 'cluster_name_on_cloud', None)
        if not (isinstance(args, dict) and args.get('gcp_queued_resource') and
                isinstance(zone, str) and isinstance(name_on_cloud, str)):
            return True
        if zone not in listed:
            try:
                listed[zone] = set(_zone_queued_resources(zone)[1])
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(f'Counting INIT clusters in {zone} without '
                               'checking their queued resources: '
                               f'{common_utils.format_exception(e)}')
                listed[zone] = None
        owners = listed[zone]
        return owners is None or name_on_cloud in owners

    for record in _cluster_records():
        status = record.get('status')
        if status not in (status_lib.ClusterStatus.UP,
                          status_lib.ClusterStatus.INIT):
            continue
        visible_clusters.add(str(record.get('name')))
        accelerators = _cluster_accelerators(record)
        if not accelerators:
            continue
        if (status == status_lib.ClusterStatus.INIT and
                str(record.get('name')) not in launching and
                not _holds_something(record)):
            continue
        _account(record.get('user_name'), accelerators,
                 int(record.get('num_nodes') or 1), _cluster_use_spot(record))

    for record in _job_records():
        status = record.get('status')
        if isinstance(
                status,
                managed_job_state.ManagedJobStatus) and status.is_terminal():
            continue
        visible_jobs.add(str(record.get('job_name')))
        if record.get('pool'):
            # The job runs on a pool worker, which is counted as a cluster.
            continue
        if _job_cluster_name(record) in visible_clusters:
            # The job's cluster is counted above.
            continue
        accelerators = record.get('accelerators')
        num_nodes = 1
        if not accelerators:
            match = _JOB_RESOURCES_RE.match(str(record.get('resources') or ''))
            if match is None:
                continue
            num_nodes = int(match.group(1))
            accelerators = {
                name: int(count)
                for name, count in _ACC_DEMAND_RE.findall(match.group(2))
            }
        if not accelerators:
            continue
        use_spot = '[Spot]' in str(record.get('resources') or '')
        _account(record.get('user_name'), accelerators, num_nodes, use_spot)

    for reservation in pending_reservations(visible_clusters, visible_jobs):
        if reservation.get('unit') != unit:
            logger.warning(f'Ignoring a TPU reservation in {reservation!r}: '
                           f'the quota unit is now {unit}.')
            continue
        user_usage = by_user.setdefault(str(reservation.get('user') or ''), {})
        for family, amount in reservation.get('demand', {}).items():
            user_usage[family] = user_usage.get(family, 0) + int(amount)
            total[family] = total.get(family, 0) + int(amount)
    return by_user, total


def _gated_requests_with_status(
        status: api_requests.RequestStatus) -> List[api_requests.Request]:
    return api_requests.get_request_tasks(
        api_requests.RequestTaskFilter(
            status=[status],
            include_request_names=list(_GATED_REQUEST_DB_NAMES)))


def _parked_requests() -> List[api_requests.Request]:
    return _gated_requests_with_status(api_requests.RequestStatus.WAITING)


def _running_requests() -> List[api_requests.Request]:
    return _gated_requests_with_status(api_requests.RequestStatus.RUNNING)


def _record_admission(user: str,
                      unit: str,
                      demand: Usage,
                      cluster_name: Optional[str],
                      job_name: Optional[str],
                      queued: Optional[Dict[str, Any]] = None) -> None:
    """Stores the admitted demand on the current request.

    The reservation's ``demand`` is counted by ``current_usage`` until the
    launched cluster (or managed job, matched by name) is visible, and its
    ``queued`` requests by ``queued_snapshot`` until the cluster's queued
    resources are listed in their zone; both stop counting when the request
    leaves the RUNNING status. Outside of a request context (unit tests,
    in-process launches) there is no request row to write to.
    """
    if not common_utils.is_in_request_context():
        return
    reservation: Dict[str, Any] = {
        'user': user,
        'unit': unit,
        'demand': demand,
        'cluster': cluster_name,
        'job': job_name,
    }
    if queued is not None:
        reservation['queued'] = queued
    with api_requests.update_request(
            common_utils.get_current_request_id()) as request:
        if request is None:
            return
        request.status_msg = f'{_ADMITTED_MARKER} {json.dumps(reservation)}'


def admitted_reservations() -> List[Dict[str, Any]]:
    """Reservations of the other admitted requests that are still RUNNING."""
    current_id = common_utils.get_current_request_id()
    reservations = []
    for request in _running_requests():
        if request.request_id == current_id:
            continue
        status_msg = request.status_msg or ''
        if not status_msg.startswith(_ADMITTED_MARKER):
            continue
        try:
            reservation = json.loads(status_msg[len(_ADMITTED_MARKER):])
        except ValueError:
            logger.warning(f'Request {request.request_id} carries a '
                           f'malformed TPU reservation: {status_msg!r}')
            continue
        reservations.append(reservation)
    return reservations


def pending_reservations(visible_clusters: Set[str],
                         visible_jobs: Set[str]) -> List[Dict[str, Any]]:
    """Reservations of admitted requests that are not yet visible as usage.

    A reservation whose cluster or job name is visible is dropped: the
    cluster or job records already count it.
    """
    return [
        reservation for reservation in admitted_reservations()
        if reservation.get('cluster') not in visible_clusters and
        reservation.get('job') not in visible_jobs
    ]


def _zone_queued_resources(zone: str) -> Tuple[int, Dict[str, List[str]]]:
    """The zone's queued-resource requests, and the states of each cluster's.

    Lists every request in the zone, whatever its state and owner, since GCP
    counts all of them against the zone's limit. A request's owner is the
    cluster-name label of its nodes, keyed by the cluster's name on the cloud.
    """
    # pylint: disable=import-outside-toplevel
    from sky.clouds import gcp as gcp_cloud
    from sky.provision.gcp import instance_utils
    project_id = gcp_cloud.GCP.get_project_id()
    resources = instance_utils.GCPTPUVMInstance.load_resource().projects(
    ).locations().queuedResources()
    request = resources.list(parent=f'projects/{project_id}/locations/{zone}')
    count = 0
    owners: Dict[str, List[str]] = {}
    while request is not None:
        response = request.execute(num_retries=2)
        if response.get('unreachable'):
            raise RuntimeError('Queued resources are unreachable: '
                               f'{response["unreachable"]}')
        for resource in response.get('queuedResources', []):
            count += 1
            for spec in resource.get('tpu', {}).get('nodeSpec', []):
                owner = spec.get('node', {}).get('labels',
                                                 {}).get(_CLUSTER_NAME_LABEL)
                if owner:
                    owners.setdefault(owner, []).append(
                        resource.get('state', {}).get('state', ''))
                    break
        request = resources.list_next(request, response)
    return count, owners


# The TPU API answers 403 ("Location ... is not found or access is
# unauthorized") or 404 for a zone the project cannot use. A launch there
# fails at GCP whatever the quota says, so the zone is not gated.
_ZONE_UNAVAILABLE_STATUSES = (403, 404)


class ZoneUnavailableError(Exception):
    """The TPU API refuses to list a zone's queued resources."""


# ====== Reclaiming borrowed queued-resource requests ======
# A user over their queued-resource share in a zone holds requests borrowed
# from the users within theirs. When a user within their share finds the zone
# full, ``reclaim_queued`` tears down enough of the borrowers' clusters to make
# room: requests not yet listed or still waiting first, then running ones,
# most-over-share user first.
#
# A cluster goes down through a ``sky.down`` request of its own, the path
# SkyPilot already uses for it. The GCP provisioner tears a queued-resource
# cluster down only from inside a request for that very cluster (its durable
# wait journal checks the cluster's hash against the request's), so a
# teardown run inside the waiting user's launch request would be refused:
#
# - a pool worker through its pool's controller
#   (``/controller/terminate_replica``), which then launches a replacement
#   whose launch the policy parks behind the users within their share;
# - a managed job's cluster through ``sky.client.sdk.down``, as the pool
#   controller tears its workers down; the jobs controller treats the lost
#   cluster as a preemption and relaunches it, and the policy parks that
#   launch the same way;
# - any other cluster, such as one from ``sky launch``, through the same
#   ``sky.down``. Nothing relaunches it: its owner launches it again, and the
#   policy parks that launch like any other.
#
# A reclaim is recorded in ``RECLAIMS_FILE`` until its cluster's requests
# leave the zone, or ``RECLAIM_TIMEOUT_SECONDS`` pass, so the waiter's retries
# do not reclaim the same capacity twice. Every call runs under the policy's
# admission lock, which serializes the file's readers and writers.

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


def _reclaim_timed_out(entry: Dict[str, Any], now: float) -> bool:
    return now - float(entry.get('started_at', 0)) > RECLAIM_TIMEOUT_SECONDS


def unfinished_reclaims(reclaims: Dict[str, Dict[str, Any]], zone: str,
                        holdings: List[Holding],
                        now: float) -> Dict[str, Dict[str, Any]]:
    """The recorded reclaims in a zone that still run: the cluster holds
    requests there, and the reclaim has not timed out. Only reads."""
    present = {h.cluster for h in holdings}
    return {
        cluster: entry
        for cluster, entry in reclaims.items()
        if entry.get('zone') == zone and cluster in present and
        not _reclaim_timed_out(entry, now)
    }


def reclaims_in_flight(zone: str, holdings: List[Holding],
                       now: float) -> Dict[str, Dict[str, Any]]:
    """The reclaims in a zone whose cluster still holds requests there.

    Prunes, and saves, the reclaims that finished (the cluster's requests left
    the zone) or timed out.
    """
    reclaims = load_reclaims()
    present = {h.cluster for h in holdings}
    unfinished = unfinished_reclaims(reclaims, zone, holdings, now)
    kept: Dict[str, Dict[str, Any]] = {}
    for cluster, entry in reclaims.items():
        if entry.get('zone') != zone or cluster in unfinished:
            kept[cluster] = entry
        elif cluster in present:
            logger.warning(f'Reclaim of {cluster} in {zone} timed out; it may '
                           'be reclaimed again.')
    if kept != reclaims:
        save_reclaims(kept)
    return unfinished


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


def victim_classifier(
        job_records: List[Dict[str,
                               Any]]) -> Callable[[Holding], Optional[Victim]]:
    """Classifies a holding as a pool worker, a managed job's cluster or
    any other cluster; every holding is reclaimable."""
    job_clusters = {
        name for name in (_job_cluster_name(record)
                          for record in job_records
                          if not record.get('pool')) if name is not None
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


def terminate_victim(victim: Victim) -> None:
    """Starts tearing down a victim's cluster through its native path."""
    if victim.kind == KIND_POOL_WORKER:
        assert victim.pool is not None and victim.replica_id is not None
        _terminate_pool_worker(victim.pool, victim.replica_id)
    else:
        _terminate_cluster(victim.holding.cluster)


def reclaim_queued(zone: str, needed: int, holdings: List[Holding],
                   by_user: Dict[str, int], share_of: Callable[[str],
                                                               Optional[int]],
                   for_user: str, job_records: List[Dict[str, Any]]) -> int:
    """Reclaims ``needed`` requests in a zone for ``for_user``.

    Counts the reclaims already in flight first, and starts only what they
    do not cover. Returns the requests now being reclaimed, in flight or new.
    """
    now = time.time()
    pending = reclaims_in_flight(zone, holdings, now)
    pending_count = sum(int(e.get('count', 0)) for e in pending.values())
    if pending_count >= needed:
        return pending_count
    victims = choose_victims(holdings, by_user, share_of,
                             needed - pending_count, for_user, list(pending),
                             victim_classifier(job_records))
    reclaims = load_reclaims()
    started = 0
    for victim in victims:
        holding = victim.holding
        try:
            terminate_victim(victim)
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


PENDING_STATE = 'PENDING'


def _launching_in(record: Dict[str, Any], zone: str) -> bool:
    """Whether a live cluster requests queued resources in the zone."""
    if record.get('status') not in (status_lib.ClusterStatus.UP,
                                    status_lib.ClusterStatus.INIT):
        return False
    launched = getattr(record.get('handle'), 'launched_resources', None)
    args = getattr(launched, 'accelerator_args', None)
    return (getattr(launched, 'zone', None) == zone and
            isinstance(args, dict) and bool(args.get('gcp_queued_resource')))


def _active_launch_clusters() -> Set[str]:
    """Clusters with a launch request that is pending, running or waiting."""
    statuses = [
        api_requests.RequestStatus.PENDING,
        api_requests.RequestStatus.RUNNING,
        api_requests.RequestStatus.WAITING,
    ]
    return {
        str(request.cluster_name)
        for request in api_requests.get_request_tasks(
            api_requests.RequestTaskFilter(
                status=statuses,
                include_request_names=[_CLUSTER_LAUNCH_DB_NAME]))
        if request.cluster_name
    }


def queued_snapshot(
    zone: str,
    exclude_cluster: Optional[str] = None
) -> Tuple[int, Dict[str, int], List[Holding]]:
    """The queued-resource requests in a zone: in total, per user, and per
    live cluster that owns some.

    GCP's list of the zone's requests, plus those GCP does not list yet: a
    live cluster's in the zone whose launch is active (one per node), and an
    admitted launch's whose cluster is not visible yet. GCP lists a request a while after creating
    it, and a launch waiting for TPU capacity is no longer RUNNING, so it
    carries no reservation; its cluster is what still counts it. A listed
    request counts against the user of the live cluster that owns it; one
    that no live cluster owns counts in the total only. A failure to list
    parks the request, since admitting it blind could exceed the zone's
    limit.
    """
    try:
        count, owners = _zone_queued_resources(zone)
    except Exception as e:  # pylint: disable=broad-except
        status = getattr(getattr(e, 'resp', None), 'status', None)
        if status in _ZONE_UNAVAILABLE_STATUSES:
            raise ZoneUnavailableError(
                f'The TPU API refuses to list queued resources in {zone} '
                f'(HTTP {status}): {common_utils.format_exception(e)}') from e
        raise paused_error(f'Failed to list the queued resources in {zone} '
                           'for the TPU quota: '
                           f'{common_utils.format_exception(e)}') from e
    by_user: Dict[str, int] = {}
    holdings: List[Holding] = []
    visible: Set[str] = set()
    launching = _active_launch_clusters()
    for record in _cluster_records():
        cluster = str(record.get('name'))
        visible.add(cluster)
        name_on_cloud = getattr(record.get('handle'), 'cluster_name_on_cloud',
                                None)
        if not isinstance(name_on_cloud, str):
            continue
        user = str(record.get('user_name') or '')
        if name_on_cloud in owners:
            states = owners[name_on_cloud]
        elif (_launching_in(record, zone) and cluster in launching and
              cluster != exclude_cluster):
            # Only a cluster whose launch is still active: a record left in
            # INIT by a failed or abandoned launch holds no request. The
            # launch being admitted is not counted twice: its own cluster's
            # record is the request it is asking for.
            states = [PENDING_STATE] * int(record.get('num_nodes') or 1)
            count += len(states)
        else:
            continue
        by_user[user] = by_user.get(user, 0) + len(states)
        holdings.append(Holding(user, cluster, name_on_cloud, states))
    for reservation in admitted_reservations():
        queued = reservation.get('queued')
        if not queued or queued.get('zone') != zone:
            continue
        if str(reservation.get('cluster')) in visible:
            # The cluster's requests are counted above, listed or not.
            continue
        amount = int(queued.get('count', 0))
        user = str(reservation.get('user') or '')
        count += amount
        by_user[user] = by_user.get(user, 0) + amount
    return count, by_user, holdings


def _admission_lock() -> locks.DistributedLock:
    return locks.get_lock(ADMISSION_LOCK_ID,
                          timeout=ADMISSION_LOCK_TIMEOUT_SECONDS)


def under_share_waiters(family: str, user_id: str) -> List[str]:
    """IDs of parked requests of other users within their share of family."""
    waiters = []
    for request in _parked_requests():
        if request.user_id == user_id:
            continue
        match = _WAITING_MARKER_RE.search(request.status_msg or '')
        if match is None:
            continue
        if match.group(1) == family and match.group(2) == 'under':
            waiters.append(request.request_id)
    return waiters


def _waiting_marker(family: str, over_share: bool) -> str:
    return f'[tpu-quota {family} {"over" if over_share else "under"}-share]'


# The markers that open a parked request's reason, and the retry note the
# executor appends to it (see ``executor._waiting_status_msg``).
_LEADING_MARKERS_RE = re.compile(r'^(?:\[tpu-quota [^\]]*\]\s*)+')
_RETRY_NOTE_RE = re.compile(r'\s*\((?:retrying in \d+s|waiting to resume)\)$')


def quota_holds() -> Dict[str, str]:
    """The launches this policy holds, as {cluster name: reason}.

    A launch is held while its request is parked under a waiting marker: the
    pool or the zone's queued-resource cap is full, or the user is over their
    share while users within theirs wait. The held launch has not reached the
    cloud. A request parked for the admission lock carries no marker and is
    not a hold.
    """
    holds = {}
    for request in _parked_requests():
        status_msg = request.status_msg or ''
        if (request.cluster_name is None or
                _WAITING_MARKER_RE.match(status_msg) is None):
            continue
        reason = _LEADING_MARKERS_RE.sub('', status_msg)
        holds[request.cluster_name] = _RETRY_NOTE_RE.sub('', reason)
    return holds


class TPUQuotaPolicy(admin_policy.AdminPolicy):
    """Parks TPU launches that exceed the user's share while the pool is full.

    See the module docstring for the quota file format and the semantics.
    """

    # Pool workers and jobs' clusters are launched by the controllers, whose
    # requests carry a config without 'admin_policy'; they are gated only if
    # the API server applies this policy to them from its own config.
    applies_to_controller_launches = True

    @classmethod
    def validate_and_mutate(
        cls, user_request: admin_policy.UserRequest
    ) -> admin_policy.MutatedUserRequest:
        passthrough = admin_policy.MutatedUserRequest(
            task=user_request.task,
            skypilot_config=user_request.skypilot_config)
        if user_request.at_client_side:
            return passthrough
        if _is_pool_job_request(user_request):
            return passthrough
        gated = user_request.request_name in _GATED_REQUESTS
        queued_gated = user_request.request_name in _QUEUED_GATED_REQUESTS
        defines_workers = (user_request.request_name
                           in _WORKER_DEFINING_REQUESTS)
        if not gated and not queued_gated and not defines_workers:
            return passthrough
        quota = load_quota()
        if quota is None:
            return passthrough
        demand: Usage = {}
        if gated or defines_workers:
            # A job's cluster launch is not gated on TPU shares: the job's
            # submission was, and the job keeps counting until its cluster
            # is visible, so gating its cluster too would count it twice.
            demand = quota.fold(task_demand(user_request.task, quota.unit))
        queued = None
        if queued_gated and quota.governs_queued_resources:
            try:
                queued = task_queued_demand(user_request.task)
            except Exception as e:  # pylint: disable=broad-except
                logger.warning('Failed to resolve the zones of a queued '
                               'resource for the TPU quota; not gating it: '
                               f'{common_utils.format_exception(e)}')
        if not demand and queued is None:
            return passthrough
        for family, amount in demand.items():
            pool = quota.pool[family]
            if amount > pool:
                noun = 'worker' if defines_workers else 'request'
                with ux_utils.print_exception_no_traceback():
                    raise ValueError(
                        f'The {noun} needs {amount} {family} {quota.unit}, '
                        f'more than the pool of {pool}. It can never be '
                        'admitted.')
        if defines_workers:
            return passthrough

        assert user_request.user is not None, (
            'Failed to get the user initiating the request.')
        try:
            with _admission_lock():
                cls._admit(user_request, quota, demand, queued)
        except locks.LockTimeout:
            cls.park('Waiting for the TPU quota admission lock.')
        return passthrough

    @classmethod
    def _admit(cls,
               user_request: admin_policy.UserRequest,
               quota: Quota,
               demand: Usage,
               queued: Optional[QueuedDemand] = None) -> None:
        """Parks the request unless it fits; records the admission otherwise.

        Runs under the admission lock, so the usage read here cannot change
        before the reservation is recorded.
        """
        assert user_request.user is not None
        user = user_request.user.name or ''
        by_user, total = current_usage(quota.unit)
        by_user = {name: quota.fold(usage) for name, usage in by_user.items()}
        total = quota.fold(total)
        for family, amount in demand.items():
            limit = quota.user_limit(user, family)
            pool = quota.pool[family]
            mine = by_user.get(user, {}).get(family, 0)
            used = total.get(family, 0)
            over_share = mine + amount > limit
            marker = _waiting_marker(family, over_share)
            if used + amount > pool:
                cls.park(f'{marker} {user} is at {mine}/{limit} {family} '
                         f'{quota.unit} and the pool is full ({used}/{pool}). '
                         f'Waiting for {amount} {quota.unit} to free up.')
            if over_share:
                waiters = under_share_waiters(family, user_request.user.id)
                if waiters:
                    cls.park(f'{marker} {user} is at {mine}/{limit} {family} '
                             f'{quota.unit}; {len(waiters)} request(s) of '
                             'users within their share wait for the same '
                             'family. Yielding to them.')
                logger.info(f'User {user} borrows {amount} {family} '
                            f'{quota.unit}: {mine} + {amount} > share {limit}, '
                            f'pool {used} + {amount} <= {pool}.')
        cluster_name = None
        if user_request.request_options is not None:
            cluster_name = user_request.request_options.cluster_name
        queued_reservation = cls._admit_queued(user, user_request.user.id,
                                               quota, queued, cluster_name)
        if queued_reservation is None:
            _record_admission(user, quota.unit, demand, cluster_name,
                              user_request.task.name)
        else:
            _record_admission(user, quota.unit, demand, cluster_name,
                              user_request.task.name, queued_reservation)

    @classmethod
    def _admit_queued(
            cls,
            user: str,
            user_id: str,
            quota: Quota,
            queued: Optional[QueuedDemand],
            cluster_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Parks the request unless a candidate zone has room for its queued
        resources; returns the reservation to record, which names the zone
        only when there is a single candidate.

        Within their share, a user waiting for a full zone has borrowed
        requests reclaimed for them (with ``reclaim_queued_resources``). Over
        their share, a user borrows while the zone has room, and yields to
        users within their share who wait for the same zone.
        """
        if queued is None:
            return None
        zones, count = queued
        if any(
                quota.queued_limit(zone) is None and
                quota.queued_user_limit(user, zone) is None for zone in zones):
            # The launch can land in a zone that is not governed.
            return None
        reasons = []
        reclaim_in = None
        for zone in zones:
            limit = quota.queued_limit(zone)
            share = quota.queued_user_limit(user, zone)
            try:
                used, by_user, holdings = queued_snapshot(zone, cluster_name)
            except ZoneUnavailableError as e:
                # Not gated: the launch fails at GCP with its own error
                # rather than waiting on a zone it cannot use.
                logger.warning(f'Not gating queued resources in {zone}: {e}')
                return None
            if any(h.cluster == cluster_name and h.states[0] != PENDING_STATE
                   for h in holdings):
                # The cluster already holds its requests in the zone, as
                # when a launch reuses a cluster that is up: it asks for
                # none.
                return None
            mine = by_user.get(user, 0)
            over_share = share is not None and mine + count > share
            family = f'queued:{zone}'
            marker = _waiting_marker(family, over_share)
            state = (f'{user} at {mine}/{"-" if share is None else share}, '
                     f'zone at {used}/{"-" if limit is None else limit}')
            if limit is not None and used + count > limit:
                reasons.append((marker, f'{zone}: {state}'))
                if not over_share and reclaim_in is None:
                    reclaim_in = (zone, used + count - limit, holdings, by_user)
                continue
            if over_share and under_share_waiters(family, user_id):
                reasons.append((marker, f'{zone}: {state}; users within '
                                'their share wait for this zone'))
                continue
            if over_share:
                logger.info(f'User {user} borrows {count} queued-resource '
                            f'request(s) in {zone}: {state}.')
            if len(zones) != 1:
                return None
            return {'zone': zone, 'count': count}
        details = '; '.join(reason for _, reason in reasons)
        if reclaim_in is not None and quota.reclaim_queued_resources:
            zone, needed, holdings, by_user = reclaim_in
            reclaiming = reclaim_queued(
                zone, needed, holdings, by_user,
                lambda other: quota.queued_user_limit(other, zone), user,
                _job_records())
            if reclaiming:
                details += (f'; reclaiming {reclaiming} borrowed request(s) '
                            f'in {zone}')
        cls.park(f'{reasons[0][0]} [tpu-quota queued-resources] {user} waits '
                 f'for {count} queued-resource request(s): {details}.')

    @staticmethod
    def park(message: str) -> NoReturn:
        raise paused_error(message)
