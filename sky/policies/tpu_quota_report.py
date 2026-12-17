"""The TPU quota as the dashboard shows and edits it.

``quota_report`` reads the quota file of ``sky.policies.tpu_quota``, the usage
that the policy counts against it, the queued-resource requests of each named
zone, and the GCP quota limits for TPUs from the Service Usage API.
``update_quota_file`` validates an edited file and replaces the old one.
"""
import copy
import hashlib
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import filelock

from sky import sky_logging
from sky.policies import tpu_quota
from sky.policies import tpu_quota_check
from sky.utils import common_utils
from sky.utils import yaml_utils

logger = sky_logging.init_logger(__name__)

# A Compute Engine metric about TPUs names them as a word of its own:
# `tpu_podslice_v4`, `preemptible_tpu7`, `tpus_per_tpu_family`, but not
# `get_serial_port_output_requests`.
_COMPUTE_TPU_METRIC_RE = re.compile(r'(^|_)tpus?(_|\d|$)')
# `gcp` is read by the dashboard only (`tpu_quota_check`); the policy
# ignores it.
_MAPPING_KEYS = ('pool', 'per_user', 'queued_resources',
                 'per_user_queued_resources', 'gcp')
_BOOL_KEYS = ('reclaim_queued_resources',)
QUOTA_FILE_KEYS = ('unit',) + _MAPPING_KEYS + _BOOL_KEYS
# The services whose quotas govern TPUs: the TPU API (TPU VMs and queued
# resources) and Compute Engine (TPU slices of the Compute Engine API).
GCP_QUOTA_SERVICES = ('tpu.googleapis.com', 'compute.googleapis.com')
_LOCK_TIMEOUT_SECONDS = 10
# GCP quota limits change only when someone files a quota request, while
# reading them takes seconds (Compute Engine lists hundreds of metrics), so a
# worker process reuses what it read for this long.
GCP_CACHE_SECONDS = 600
_gcp_cache: Optional[Dict[str, Any]] = None


def _sha256(content: Optional[str]) -> Optional[str]:
    if content is None:
        return None
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _read_quota_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def parse_quota(content: str) -> tpu_quota.Quota:
    """Parses and validates the text of a quota file.

    Raises:
        ValueError: the text is not a valid quota file.
    """
    return parse_quota_file(content)[0]


def parse_quota_file(
        content: str) -> Tuple[tpu_quota.Quota, tpu_quota_check.GcpMap]:
    """Parses and validates a quota file, with its ``gcp`` section.

    Raises:
        ValueError: the text is not a valid quota file.
    """
    try:
        config = yaml_utils.safe_load(content)
    except Exception as e:  # pylint: disable=broad-except
        raise ValueError(f'The quota file is not valid YAML: {e}') from e
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError('The quota file must be a mapping.')
    unknown = sorted(set(config) - set(QUOTA_FILE_KEYS))
    if unknown:
        raise ValueError(f'Unknown keys in the quota file: {unknown}. '
                         f'Expected only {list(QUOTA_FILE_KEYS)}.')
    for section in _MAPPING_KEYS:
        value = config.get(section)
        if value is not None and not isinstance(value, dict):
            raise ValueError(f'`{section}` must be a mapping.')
    for key in _BOOL_KEYS:
        value = config.get(key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f'`{key}` must be true or false.')
    for section in ('per_user', 'per_user_queued_resources'):
        for user, limits in (config.get(section) or {}).items():
            if limits is not None and not isinstance(limits, dict):
                raise ValueError(f'`{section}.{user}` must be a mapping.')
    try:
        quota = tpu_quota.Quota.from_dict(config)
    except (TypeError, ValueError) as e:
        raise ValueError(f'Invalid quota file: {e}') from e
    for key, value in quota.pool.items():
        if value < 0:
            raise ValueError(f'`pool.{key}` is negative: {value}.')
    for user, limits in quota.per_user.items():
        for key, value in limits.items():
            if key not in quota.pool:
                raise ValueError(f'`per_user.{user}.{key}` limits a key that '
                                 '`pool` does not have.')
            if value < 0:
                raise ValueError(f'`per_user.{user}.{key}` is negative: '
                                 f'{value}.')
    for zone, value in quota.queued_resources.items():
        if value < 0:
            raise ValueError(f'`queued_resources.{zone}` is negative: '
                             f'{value}.')
    for user, limits in quota.per_user_queued_resources.items():
        for zone, value in limits.items():
            if value < 0:
                raise ValueError(f'`per_user_queued_resources.{user}.{zone}` '
                                 f'is negative: {value}.')
    gcp_map = tpu_quota_check.parse_gcp_map(config.get('gcp'), quota.pool)
    return quota, gcp_map


def _pool_rows(quota: tpu_quota.Quota) -> Dict[str, Any]:
    """The limit and usage of each pool key, in total and per user."""
    by_user, total = tpu_quota.current_usage(quota.unit)
    by_user = {
        user: quota.fold(usage)
        for user, usage in by_user.items()
        if quota.fold(usage)
    }
    total = quota.fold(total)
    default = quota.per_user.get('default', {})
    rows = []
    for key in sorted(quota.pool):
        rows.append({
            'key': key,
            'pool': quota.pool[key],
            'used': total.get(key, 0),
            'default_share': default.get(key),
            'users': {
                user: usage[key]
                for user, usage in sorted(by_user.items())
                if usage.get(key)
            },
        })
    return {'rows': rows, 'by_user': by_user}


def _queued_zones(quota: tpu_quota.Quota, gcp_zones: Set[str]) -> List[str]:
    """The zones the report lists: every zone the quota file names, every
    zone where GCP sets a queued-resource limit of its own (``gcp_zones``),
    and the zone of every live cluster that requested a queued resource."""
    zones: Set[str] = {
        zone for zone in quota.queued_resources
        if zone != tpu_quota.DEFAULT_ZONE_KEY
    }
    zones.update(gcp_zones)
    for limits in quota.per_user_queued_resources.values():
        zones.update(
            zone for zone in limits if zone != tpu_quota.DEFAULT_ZONE_KEY)
    for record in tpu_quota._cluster_records():  # pylint: disable=protected-access
        launched = getattr(record.get('handle'), 'launched_resources', None)
        zone = getattr(launched, 'zone', None)
        args = getattr(launched, 'accelerator_args', None)
        if (isinstance(zone, str) and isinstance(args, dict) and
                args.get('gcp_queued_resource')):
            zones.add(zone)
    return sorted(zones)


def _default_queued_user_limit(quota: tpu_quota.Quota,
                               zone: str) -> Optional[int]:
    """The cap of a user with no entry of their own in a zone."""
    limits = quota.per_user_queued_resources.get('default') or {}
    for key in (zone, tpu_quota.DEFAULT_ZONE_KEY):
        if key in limits:
            return limits[key]
    return None


def _queued_rows(quota: tpu_quota.Quota,
                 gcp_zones: Set[str]) -> List[Dict[str, Any]]:
    """Each zone's requests against its cap, and each user's against their
    share.

    ``unowned`` is the requests that count in the zone's total but against no
    user: those no live cluster owns. ``reclaiming`` is the borrowed clusters
    being torn down for users within their share, and the requests each
    holds. The policy prunes its reclaim record only when it next reclaims in
    the zone, so a recorded reclaim is left out once its cluster's requests
    are gone or it timed out.
    """
    reclaims = tpu_quota.load_reclaims()
    rows = []
    for zone in _queued_zones(quota, gcp_zones):
        row: Dict[str, Any] = {
            'zone': zone,
            'limit': quota.queued_limit(zone),
            'default_user_limit': _default_queued_user_limit(quota, zone),
            'used': None,
            'unowned': None,
            'users': {},
            'reclaiming': {},
            'error': None,
        }
        try:
            used, by_user, holdings = tpu_quota.queued_snapshot(zone)
        except Exception as e:  # pylint: disable=broad-except
            row['error'] = common_utils.format_exception(e)
            rows.append(row)
            continue
        row['used'] = used
        row['unowned'] = used - sum(by_user.values())
        row['users'] = {
            user: {
                'used': count,
                'limit': quota.queued_user_limit(user, zone),
            } for user, count in sorted(by_user.items()) if count
        }
        unfinished = tpu_quota.unfinished_reclaims(reclaims, zone, holdings,
                                                   time.time())
        row['reclaiming'] = {
            cluster: {
                'user': entry.get('user'),
                'for_user': entry.get('for_user'),
                'count': entry.get('count'),
            } for cluster, entry in sorted(unfinished.items())
        }
        rows.append(row)
    return rows


def _per(unit: str) -> str:
    """What a quota bucket is counted per: 'zone', 'region' or 'project'."""
    for dimension in ('zone', 'region'):
        if '{' + dimension + '}' in unit:
            return dimension
    return 'project'


def _scope(unit: str, dimensions: Dict[str, str]) -> str:
    """Where a quota bucket applies, e.g. 'us-central2-b' or 'each zone'."""
    if dimensions:
        return ', '.join(dimensions[k] for k in sorted(dimensions))
    for dimension in ('zone', 'region'):
        if '{' + dimension + '}' in unit:
            return f'each {dimension}'
    return 'project'


def _is_tpu_metric(service: str, metric: Dict[str, Any]) -> bool:
    name = metric.get('metric', '').lower()
    if service == 'tpu.googleapis.com':
        # The per-minute API request rates are not capacity.
        return '/qps/' not in name
    return _COMPUTE_TPU_METRIC_RE.search(name.split('/')[-1]) is not None


def _gcp_metrics(service: str) -> List[Dict[str, Any]]:
    """The consumer quota metrics of a service, from the Service Usage API."""
    # pylint: disable=import-outside-toplevel
    from sky.adaptors import gcp
    from sky.clouds import gcp as gcp_cloud
    project_id = gcp_cloud.GCP.get_project_id()
    metrics = gcp.build(
        'serviceusage', 'v1beta1', credentials=None,
        cache_discovery=False).services().consumerQuotaMetrics()
    request = metrics.list(parent=f'projects/{project_id}/services/{service}',
                           view='BASIC')
    result: List[Dict[str, Any]] = []
    while request is not None:
        response = request.execute(num_retries=2)
        result.extend(response.get('metrics', []))
        request = metrics.list_next(request, response)
    return result


def _gcp_queued_zones(rows: List[Dict[str, Any]]) -> Set[str]:
    """The zones where the TPU API sets a queued-resource limit of its own."""
    return {
        row['scope']
        for row in rows
        if row['service'] == 'tpu.googleapis.com' and
        row['metric'] == 'queuedResources' and row['scope'] != 'project' and
        not row['scope'].startswith('each ')
    }


def _gcp_error(error: Exception) -> str:
    """An API error as its HTTP status and message, without the details.

    The Service Usage API's 403 carries the help token, the violations and a
    troubleshooter URL, well over a thousand characters, while its message
    ("Permission denied to get quota on service [...]") is what to act on:
    the server's identity needs ``serviceusage.quotas.get``.
    """
    status = getattr(getattr(error, 'resp', None), 'status', None)
    reason = getattr(error, 'reason', None)
    if status is None or not reason:
        return common_utils.format_exception(error)
    message = str(reason).split('\n', 1)[0]
    if int(status) == 403:
        message += ' (the API server\'s identity needs serviceusage.quotas.get)'
    return f'HTTP {status}: {message}'


def gcp_tpu_quotas() -> Dict[str, Any]:
    """``read_gcp_tpu_quotas``, reused for ``GCP_CACHE_SECONDS``.

    A read that failed for any service is not reused, so the next request
    tries again.
    """
    global _gcp_cache  # pylint: disable=global-statement
    now = time.time()
    if (_gcp_cache is None or
            now - _gcp_cache['fetched_at'] >= GCP_CACHE_SECONDS):
        result = read_gcp_tpu_quotas()
        result['fetched_at'] = now
        if result['errors']:
            _gcp_cache = None
            return result
        _gcp_cache = result
    # Callers mark rows (`checked_for`), so each gets its own copy.
    return copy.deepcopy(_gcp_cache)


def read_gcp_tpu_quotas() -> Dict[str, Any]:
    """The GCP quota limits for TPUs, one row per bucket that sets a limit.

    Buckets with no limit (-1) are left out. A service that
    cannot be read is reported in ``errors`` and leaves the others intact.
    """
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    for service in GCP_QUOTA_SERVICES:
        try:
            metrics = _gcp_metrics(service)
        except Exception as e:  # pylint: disable=broad-except
            errors.append(f'{service}: {_gcp_error(e)}')
            continue
        for metric in metrics:
            if not _is_tpu_metric(service, metric):
                continue
            for limit in metric.get('consumerQuotaLimits', []):
                unit = limit.get('unit', '')
                for bucket in limit.get('quotaBuckets', []):
                    value = bucket.get('effectiveLimit')
                    # -1 is unlimited; 0 is kept, since it forbids the
                    # resource where it applies.
                    if value is None or int(value) < 0:
                        continue
                    dimensions = bucket.get('dimensions') or {}
                    rows.append({
                        'service': service,
                        'metric': metric.get('metric', '').split('/')[-1],
                        'display_name': metric.get('displayName'),
                        'scope': _scope(unit, dimensions),
                        'per': _per(unit),
                        'limit': int(value),
                        'default_limit': (int(bucket['defaultLimit']) if
                                          'defaultLimit' in bucket else None),
                    })
    rows.sort(key=lambda r: (r['service'], r['metric'], r['scope']))
    return {'rows': rows, 'errors': errors}


def quota_report() -> Dict[str, Any]:
    """Everything the dashboard's quota page shows.

    A part that fails to load carries its error in the report rather than
    failing the whole request, so a GCP permission problem still leaves the
    SkyPilot quota visible.
    """
    path = tpu_quota.quota_file_path()
    content = _read_quota_file(path)
    report: Dict[str, Any] = {
        'path': path,
        'content': content,
        'sha256': _sha256(content),
        'error': None,
        'unit': None,
        'pool': [],
        'per_user': {},
        'per_user_queued_resources': {},
        'reclaim_queued_resources': False,
        'usage_by_user': {},
        'usage_error': None,
        'queued_resources': [],
        'gcp': gcp_tpu_quotas(),
        'gcp_map': {},
        'checks': {
            'pool': {},
            'queued': {},
            'alerts': []
        },
    }
    if content is None:
        report['error'] = (f'{path} does not exist; the policy admits every '
                           'launch.')
        return report
    try:
        quota, gcp_map = parse_quota_file(content)
    except ValueError as e:
        report['error'] = (f'{e} The policy admits every launch until the file '
                           'is valid.')
        return report
    report['unit'] = quota.unit
    report['per_user'] = quota.per_user
    report['per_user_queued_resources'] = quota.per_user_queued_resources
    report['reclaim_queued_resources'] = quota.reclaim_queued_resources
    try:
        pool = _pool_rows(quota)
        report['pool'] = pool['rows']
        report['usage_by_user'] = pool['by_user']
    except Exception as e:  # pylint: disable=broad-except
        report['usage_error'] = common_utils.format_exception(e)
        report['pool'] = [{
            'key': key,
            'pool': value,
            'used': None,
            'default_share': quota.per_user.get('default', {}).get(key),
            'users': {},
        } for key, value in sorted(quota.pool.items())]
    report['queued_resources'] = _queued_rows(
        quota, _gcp_queued_zones(report['gcp']['rows']))
    report['gcp_map'] = gcp_map
    report['checks'] = tpu_quota_check.check(
        quota, gcp_map, report['gcp'],
        [row['zone'] for row in report['queued_resources']])
    return report


def update_quota_file(content: str,
                      expected_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Validates ``content`` and makes it the quota file.

    ``expected_sha256`` is the hash of the file the editor loaded; the update
    is refused if the file has changed since, so two editors cannot overwrite
    each other. The previous file is kept next to it with a ``.bak`` suffix.
    The policy rereads the file on every request, so the change applies to
    the next launch without a restart.

    Raises:
        ValueError: ``content`` is not a valid quota file, or the file changed
            since it was loaded.
    """
    parse_quota(content)
    path = tpu_quota.quota_file_path()
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    with filelock.FileLock(f'{path}.lock', timeout=_LOCK_TIMEOUT_SECONDS):
        current = _read_quota_file(path)
        if (expected_sha256 is not None and
                _sha256(current) != expected_sha256):
            raise ValueError('The quota file changed since it was loaded. '
                             'Reload it and apply the edit again.')
        if current is not None:
            with open(f'{path}.bak', 'w', encoding='utf-8') as f:
                f.write(current)
        fd, tmp_path = tempfile.mkstemp(dir=directory,
                                        prefix='.tpu_quota.',
                                        suffix='.yaml')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(content)
            if current is not None:
                os.chmod(tmp_path, os.stat(path).st_mode & 0o777)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
    logger.info(f'Updated the TPU quota file {path}.')
    return quota_report()
