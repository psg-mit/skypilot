"""Whether the TPU quota fits inside the GCP quota its launches draw on.

The quota file's ``gcp`` section names, for each pool key, the GCP API its
slices launch through and where:

.. code-block:: yaml

    gcp:
      v4-spot: {api: tpu, location: us-central2-b}
      v5p-spot: {api: compute, location: us-east5}

``api: tpu`` is the TPU API (TPU VMs and queued resources, quota service
``tpu.googleapis.com``); ``api: compute`` is the Compute Engine API (TPU slices
created as Compute Engine instances, ``compute.googleapis.com``). The two
have separate quotas with different metric names and units, so the same
family is checked against different limits depending on the API. A
``<family>-spot`` key with no entry of its own uses its family's entry.

A key is unsatisfiable when its lab-wide limit is more than the GCP limit
for its API, tier and location: the policy would admit launches that GCP
then refuses. A zone's queued-resource cap is checked the same way against
the TPU API's ``queuedResources`` limit for the zone.
"""
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sky.policies import tpu_quota

API_TPU = 'tpu'
API_COMPUTE = 'compute'
API_LABELS = {API_TPU: 'TPU API', API_COMPUTE: 'Compute Engine API'}
SERVICES = {
    API_TPU: 'tpu.googleapis.com',
    API_COMPUTE: 'compute.googleapis.com',
}
# (on-demand metric, spot metric) of each family, per API. The TPU API counts
# TensorCores for the families whose accelerator names do, and chips for the
# rest; Compute Engine counts chips.
GCP_METRICS: Dict[str, Dict[str, Tuple[str, str]]] = {
    API_TPU: {
        'v4': ('tpu-v4s-pod', 'tpu-v4s-pod-preemptible'),
        'v5p': ('tpu-v5p', 'tpu-v5p-preemptible'),
        'v5litepod': ('tpu-v5s-litepod', 'tpu-v5s-litepod-preemptible'),
        'v6e': ('tpu-v6e', 'tpu-v6e-preemptible'),
    },
    API_COMPUTE: {
        'v4': ('tpu_podslice_v4', 'preemptible_tpu_podslice_v4'),
        'v5p': ('tpu_v5p', 'preemptible_tpu_v5p'),
        'v5litepod':
            ('tpu_lite_podslice_v5', 'preemptible_tpu_lite_podslice_v5'),
        'v6e': ('tpu_v6e', 'preemptible_tpu_v6e'),
    },
}
QUEUED_METRIC = 'queuedResources'
_ZONE_RE = re.compile(r'^[a-z]+-[a-z]+\d+-[a-z]$')

STATUS_OK = 'ok'
STATUS_OVER = 'over'
STATUS_UNKNOWN = 'unknown'
STATUS_UNMAPPED = 'unmapped'

GcpMap = Dict[str, Dict[str, str]]


def parse_gcp_map(section: Any, pool: Dict[str, int]) -> GcpMap:
    """Validates the quota file's ``gcp`` section.

    Raises:
        ValueError: the section is malformed or names a key ``pool`` lacks.
    """
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError('`gcp` must be a mapping.')
    result: GcpMap = {}
    for key, entry in section.items():
        key = str(key)
        if key not in pool:
            raise ValueError(f'`gcp.{key}` names a key that `pool` does not '
                             'have.')
        if not isinstance(entry, dict):
            raise ValueError(f'`gcp.{key}` must be a mapping with `api` and '
                             '`location`.')
        unknown = sorted(set(entry) - {'api', 'location'})
        if unknown:
            raise ValueError(f'Unknown keys in `gcp.{key}`: {unknown}.')
        api = entry.get('api')
        if api not in SERVICES:
            raise ValueError(f'`gcp.{key}.api` must be one of '
                             f'{sorted(SERVICES)}, got {api!r}.')
        location = entry.get('location')
        if not isinstance(location, str) or not location:
            raise ValueError(f'`gcp.{key}.location` must be a zone or a '
                             'region.')
        result[key] = {'api': api, 'location': location}
    return result


def _is_zone(location: str) -> bool:
    return _ZONE_RE.match(location) is not None


def _counts_cores(api: str, family: str) -> bool:
    return api == API_TPU and family in tpu_quota._CORE_COUNTED_FAMILIES  # pylint: disable=protected-access


def _to_chips(api: str, family: str, limit: int) -> int:
    return limit // 2 if _counts_cores(api, family) else limit


def _row_id(row: Dict[str, Any]) -> Tuple[str, str, str]:
    return row['service'], row['metric'], row['scope']


def _bound(row: Dict[str, Any], unit: str) -> Dict[str, Any]:
    """The GCP row that decides a check, as the page shows it."""
    return {
        'metric': row['metric'],
        'scope': row['scope'],
        'limit': row['limit'],
        'unit': unit,
    }


def gcp_limit(rows: Iterable[Dict[str, Any]], service: str, metric: str,
              location: str) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
    """The tightest GCP limit of ``metric`` that bounds ``location``.

    For a zone, its zone bucket (or the per-zone default), its region's
    bucket (or the per-region default) and any project-wide bucket all
    apply; for a region, its region's and the project-wide buckets. Returns
    the smallest limit and the rows it was read from, the smallest first
    (the most specific of equal ones), or None when GCP reports no limit for
    the metric there.
    """
    of_metric = [
        r for r in rows if r['service'] == service and r['metric'] == metric
    ]
    if _is_zone(location):
        targets = [('zone', location), ('region', location.rsplit('-', 1)[0])]
    else:
        targets = [('region', location)]
    used: List[Dict[str, Any]] = []
    for per, target in targets:
        candidates = [r for r in of_metric if r.get('per') == per]
        exact = [r for r in candidates if r['scope'] == target]
        used.extend(exact or
                    [r for r in candidates if r['scope'] == f'each {per}'])
    used.extend(r for r in of_metric if r.get('per') == 'project')
    if not used:
        return None
    used.sort(key=lambda r: r['limit'])
    return used[0]['limit'], used


def _split(key: str) -> Tuple[str, bool]:
    if key.endswith(tpu_quota.SPOT_SUFFIX):
        return key[:-len(tpu_quota.SPOT_SUFFIX)], True
    return key, False


def _pool_check(quota: tpu_quota.Quota, gcp_map: GcpMap, key: str,
                rows: List[Dict[str, Any]], checked: Dict[Tuple[str, str, str],
                                                          Set[str]],
                gcp_errors: List[str]) -> Dict[str, Any]:
    family, spot = _split(key)
    mapping = gcp_map.get(key) or (gcp_map.get(family) if spot else None)
    check: Dict[str, Any] = {
        'key': key,
        'skypilot_limit': quota.pool[key],
        'api': None,
        'service': None,
        'location': None,
        'metrics': [],
        'bounds': [],
        'gcp_limit': None,
        'status': STATUS_UNMAPPED,
        'message': f'`gcp` names no API and location for `{key}`.',
    }
    if mapping is None:
        return check
    api, location = mapping['api'], mapping['location']
    service = SERVICES[api]
    check.update(api=api, service=service, location=location)
    metrics_of_family = GCP_METRICS[api].get(family)
    if metrics_of_family is None:
        check.update(status=STATUS_UNKNOWN,
                     message=f'No {API_LABELS[api]} quota metric is known '
                     f'for {family}.')
        return check
    if spot:
        metrics = [metrics_of_family[1]]
    elif f'{key}{tpu_quota.SPOT_SUFFIX}' in quota.pool:
        metrics = [metrics_of_family[0]]
    else:
        # The key governs spot and on-demand together, which GCP grants from
        # both quotas.
        metrics = list(metrics_of_family)
    check['metrics'] = metrics
    total = 0
    for metric in metrics:
        found = gcp_limit(rows, service, metric, location)
        if found is None:
            reason = ('GCP quotas could not be read: ' +
                      '; '.join(gcp_errors) if gcp_errors else
                      f'GCP reports no {metric} limit for {location}.')
            check.update(status=STATUS_UNKNOWN, message=reason)
            return check
        limit, used = found
        for row in used:
            checked.setdefault(_row_id(row), set()).add(key)
        chips = _to_chips(api, family, limit)
        check['bounds'].append(
            _bound(used[0],
                   'TensorCores' if _counts_cores(api, family) else 'chips'))
        total += chips
    check['gcp_limit'] = total
    if quota.pool[key] > total:
        check.update(status=STATUS_OVER,
                     message=f'`pool.{key}` is {quota.pool[key]} '
                     f'{quota.unit}, more than GCP grants through the '
                     f'{API_LABELS[api]} in {location} ({total} chips): '
                     f'launches past '
                     f'{total} chips are admitted and then refused by GCP.')
    else:
        check.update(status=STATUS_OK, message='')
    if quota.unit != tpu_quota.UNIT_CHIPS:
        check.update(status=STATUS_UNKNOWN,
                     message='GCP quotas are in chips; the quota file counts '
                     f'{quota.unit}, so they are not compared.')
    return check


def _queued_check(quota: tpu_quota.Quota, zone: str, rows: List[Dict[str, Any]],
                  checked: Dict[Tuple[str, str, str], Set[str]],
                  gcp_errors: List[str]) -> Dict[str, Any]:
    limit = quota.queued_limit(zone)
    check: Dict[str, Any] = {
        'zone': zone,
        'skypilot_limit': limit,
        'gcp_limit': None,
        'bounds': [],
        'status': STATUS_UNKNOWN,
        'message': '',
    }
    found = gcp_limit(rows, SERVICES[API_TPU], QUEUED_METRIC, zone)
    if found is None:
        check['message'] = ('GCP quotas could not be read: ' +
                            '; '.join(gcp_errors) if gcp_errors else
                            f'GCP reports no {QUEUED_METRIC} limit for {zone}.')
        return check
    gcp, used = found
    for row in used:
        checked.setdefault(_row_id(row), set()).add(f'queued {zone}')
    check['gcp_limit'] = gcp
    check['bounds'] = [_bound(used[0], 'requests')]
    if limit is None:
        check['status'] = STATUS_UNMAPPED
        check['message'] = (f'No queued-resource cap covers {zone}; GCP '
                            f'refuses requests past {gcp}.')
    elif limit > gcp:
        check['status'] = STATUS_OVER
        check['message'] = (f'The queued-resource cap for {zone} is {limit}, '
                            f'more than GCP accepts there ({gcp}).')
    else:
        check['status'] = STATUS_OK
    return check


def check(quota: tpu_quota.Quota, gcp_map: GcpMap, gcp: Dict[str, Any],
          zones: List[str]) -> Dict[str, Any]:
    """Checks every pool key and every listed zone against GCP.

    Marks each GCP row with ``checked_for``: the keys and zones it bounds.
    ``alerts`` lists every unsatisfiable limit, including a default share or
    a default per-user cap larger than the limit it divides.
    """
    rows = gcp.get('rows', [])
    errors = gcp.get('errors', [])
    checked: Dict[Tuple[str, str, str], Set[str]] = {}
    pool = {
        key: _pool_check(quota, gcp_map, key, rows, checked, errors)
        for key in sorted(quota.pool)
    }
    queued = {
        zone: _queued_check(quota, zone, rows, checked, errors)
        for zone in zones
    }
    for row in rows:
        row['checked_for'] = sorted(checked.get(_row_id(row), set()))
    alerts = [c['message'] for c in pool.values() if c['status'] == STATUS_OVER]
    alerts += [
        c['message'] for c in queued.values() if c['status'] == STATUS_OVER
    ]
    default = quota.per_user.get('default', {})
    for key, share in sorted(default.items()):
        if key in quota.pool and share > quota.pool[key]:
            alerts.append(f'`per_user.default.{key}` is {share}, more than '
                          f'`pool.{key}` ({quota.pool[key]}).')
    default_queued = quota.per_user_queued_resources.get('default', {})
    for zone_key, cap in sorted(default_queued.items()):
        zone_limit = quota.queued_limit(zone_key)
        if zone_limit is not None and cap > zone_limit:
            alerts.append(f'`per_user_queued_resources.default.{zone_key}` '
                          f'is {cap}, more than the zone cap ({zone_limit}).')
    return {'pool': pool, 'queued': queued, 'alerts': alerts}
