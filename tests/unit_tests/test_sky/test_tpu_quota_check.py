"""Tests for sky.policies.tpu_quota_check."""
import pytest

from sky.policies import tpu_quota
from sky.policies import tpu_quota_check as check_lib

TPU = 'tpu.googleapis.com'
COMPUTE = 'compute.googleapis.com'


def _row(service, metric, scope, per, limit):
    return {
        'service': service,
        'metric': metric,
        'display_name': metric,
        'scope': scope,
        'per': per,
        'limit': limit,
        'default_limit': None,
    }


# The buckets the lab's project reports, trimmed to the ones these tests use.
ROWS = [
    _row(TPU, 'tpu-v4s-pod', 'us-central2-b', 'zone', 256),
    _row(TPU, 'tpu-v4s-pod', 'us-central2', 'region', 256),
    _row(TPU, 'tpu-v4s-pod-preemptible', 'us-central2-b', 'zone', 256),
    _row(TPU, 'tpu-v4s-pod-preemptible', 'us-central2', 'region', 256),
    _row(TPU, 'tpu-v6e', 'each zone', 'zone', 512),
    _row(TPU, 'tpu-v6e-preemptible', 'each zone', 'zone', 1536),
    _row(TPU, 'tpu-v5p', 'each zone', 'zone', 768),
    _row(TPU, 'tpu-v5p', 'us-east5-b', 'zone', 0),
    _row(TPU, 'queuedResources', 'each zone', 'zone', 50),
    _row(TPU, 'queuedResources', 'europe-west4-a', 'zone', 200),
    _row(COMPUTE, 'tpu_v5p', 'each region', 'region', 768),
    _row(COMPUTE, 'preemptible_tpu_v5p', 'us-east5', 'region', 1536),
    _row(COMPUTE, 'preemptible_tpu_podslice_v4', 'each region', 'region', 1024),
]


def _quota(pool, per_user=None, queued=None, per_user_queued=None):
    return tpu_quota.Quota.from_dict({
        'unit': 'chips',
        'pool': pool,
        'per_user': per_user or {},
        'queued_resources': queued or {},
        'per_user_queued_resources': per_user_queued or {},
    })


@pytest.mark.parametrize('section, message', [
    ([], '`gcp` must be a mapping'),
    ({
        'v9': {
            'api': 'tpu',
            'location': 'x'
        }
    }, '`pool` does not have'),
    ({
        'v4': 'tpu'
    }, 'must be a mapping with'),
    ({
        'v4': {
            'api': 'tpu',
            'location': 'x',
            'zone': 'y'
        }
    }, 'Unknown keys'),
    ({
        'v4': {
            'api': 'gke',
            'location': 'x'
        }
    }, '`gcp.v4.api` must be'),
    ({
        'v4': {
            'api': 'tpu'
        }
    }, '`gcp.v4.location` must be'),
])
def test_parse_gcp_map_rejects(section, message):
    with pytest.raises(ValueError, match=message):
        check_lib.parse_gcp_map(section, {'v4': 8})


def test_parse_gcp_map():
    assert check_lib.parse_gcp_map(None, {}) == {}
    assert check_lib.parse_gcp_map(
        {'v4': {
            'api': 'compute',
            'location': 'us-east5'
        }}, {'v4': 8}) == {
            'v4': {
                'api': 'compute',
                'location': 'us-east5'
            }
        }


def test_gcp_limit_takes_tightest_bucket():
    # A zone's own bucket and its region's both bound it.
    limit, used = check_lib.gcp_limit(ROWS, TPU, 'tpu-v4s-pod', 'us-central2-b')
    assert limit == 256
    assert {r['scope'] for r in used} == {'us-central2-b', 'us-central2'}
    # A zone without a bucket of its own falls back to the per-zone default.
    assert check_lib.gcp_limit(ROWS, TPU, 'tpu-v6e', 'europe-west4-a')[0] == 512
    # A zero bucket forbids the resource where it applies, and comes first.
    limit, used = check_lib.gcp_limit(ROWS, TPU, 'tpu-v5p', 'us-east5-b')
    assert limit == 0
    assert used[0]['scope'] == 'us-east5-b'
    # A region is bounded by its own bucket, or the per-region default.
    assert check_lib.gcp_limit(ROWS, COMPUTE, 'preemptible_tpu_v5p',
                               'us-east5')[0] == 1536
    assert check_lib.gcp_limit(ROWS, COMPUTE, 'tpu_v5p', 'us-east5')[0] == 768
    assert check_lib.gcp_limit(ROWS, TPU, 'tpu-v4s-pod',
                               'europe-west4-a') is None


def test_pool_checks_by_api_and_tier():
    quota = _quota({
        'v4': 128,
        'v4-spot': 200,
        'v5p-spot': 768,
        'v6e': 2048,
    })
    gcp_map = {
        'v4': {
            'api': 'tpu',
            'location': 'us-central2-b'
        },
        'v5p-spot': {
            'api': 'compute',
            'location': 'us-east5'
        },
        'v6e': {
            'api': 'tpu',
            'location': 'europe-west4-a'
        },
    }
    result = check_lib.check(quota, gcp_map, {'rows': ROWS, 'errors': []}, [])
    pool = result['pool']
    # The TPU API counts v4 TensorCores: 256 cores are 128 chips.
    assert pool['v4']['status'] == 'ok'
    assert pool['v4']['gcp_limit'] == 128
    assert pool['v4']['metrics'] == ['tpu-v4s-pod']
    # Of the equal zone and region limits, the zone's decides.
    assert pool['v4']['bounds'] == [{
        'metric': 'tpu-v4s-pod',
        'scope': 'us-central2-b',
        'limit': 256,
        'unit': 'TensorCores',
    }]
    # A -spot key with no entry of its own uses its family's, against the
    # preemptible metric.
    assert pool['v4-spot']['status'] == 'over'
    assert pool['v4-spot']['location'] == 'us-central2-b'
    assert pool['v4-spot']['metrics'] == ['tpu-v4s-pod-preemptible']
    assert pool['v4-spot']['gcp_limit'] == 128
    # Compute Engine counts chips.
    assert pool['v5p-spot']['status'] == 'ok'
    assert pool['v5p-spot']['gcp_limit'] == 1536
    assert pool['v5p-spot']['service'] == COMPUTE
    assert pool['v5p-spot']['bounds'] == [{
        'metric': 'preemptible_tpu_v5p',
        'scope': 'us-east5',
        'limit': 1536,
        'unit': 'chips',
    }]
    # A key with no -spot counterpart covers both tiers, so both quotas count.
    assert pool['v6e']['metrics'] == ['tpu-v6e', 'tpu-v6e-preemptible']
    assert pool['v6e']['gcp_limit'] == 2048
    bounds = [(b['metric'], b['scope']) for b in pool['v6e']['bounds']]
    assert bounds == [('tpu-v6e', 'each zone'),
                      ('tpu-v6e-preemptible', 'each zone')]
    assert pool['v6e']['status'] == 'ok'
    assert len(result['alerts']) == 1
    assert result['alerts'][0].startswith(
        '`pool.v4-spot` is 200 chips, more than GCP grants through the TPU '
        'API in us-central2-b (128 chips)')
    # The rows a check read are marked with what they were checked for.
    marked = {(r['metric'], r['scope']): r['checked_for'] for r in ROWS}
    assert marked[('tpu-v4s-pod-preemptible', 'us-central2')] == ['v4-spot']
    assert marked[('tpu-v6e', 'each zone')] == ['v6e']
    assert marked[('preemptible_tpu_podslice_v4', 'each region')] == []


def test_unmapped_and_unknown_keys():
    quota = _quota({'v4': 8, 'v5litepod': 8, 'v3': 8})
    gcp_map = {
        'v5litepod': {
            'api': 'compute',
            'location': 'us-west4'
        },
        'v3': {
            'api': 'tpu',
            'location': 'us-central1-a'
        },
    }
    pool = check_lib.check(quota, gcp_map, {
        'rows': ROWS,
        'errors': []
    }, [])['pool']
    assert pool['v4']['status'] == 'unmapped'
    assert pool['v5litepod']['status'] == 'unknown'
    assert 'reports no tpu_lite_podslice_v5 limit' in pool['v5litepod'][
        'message']
    assert pool['v3']['status'] == 'unknown'
    assert 'No TPU API quota metric is known for v3' in pool['v3']['message']
    # Without GCP's quotas the check cannot decide, and says why.
    pool = check_lib.check(_quota({'v4': 8}),
                           {'v4': {
                               'api': 'tpu',
                               'location': 'us-central2-b'
                           }}, {
                               'rows': [],
                               'errors': ['tpu.googleapis.com: denied']
                           }, [])['pool']
    assert pool['v4']['status'] == 'unknown'
    assert 'denied' in pool['v4']['message']


def test_queued_checks_and_share_alerts():
    quota = _quota({'v4': 128},
                   per_user={'default': {
                       'v4': 200
                   }},
                   queued={
                       'default': 60,
                       'europe-west4-a': 200
                   },
                   per_user_queued={'default': {
                       'europe-west4-a': 300
                   }})
    result = check_lib.check(quota, {}, {
        'rows': ROWS,
        'errors': []
    }, ['europe-west4-a', 'us-central2-b'])
    queued = result['queued']
    assert queued['europe-west4-a']['status'] == 'ok'
    assert queued['europe-west4-a']['gcp_limit'] == 200
    assert queued['us-central2-b']['status'] == 'over'
    assert queued['us-central2-b']['gcp_limit'] == 50
    assert queued['us-central2-b']['bounds'] == [{
        'metric': 'queuedResources',
        'scope': 'each zone',
        'limit': 50,
        'unit': 'requests',
    }]
    alerts = result['alerts']
    assert any('cap for us-central2-b is 60' in a for a in alerts)
    assert any('`per_user.default.v4` is 200' in a for a in alerts)
    assert any('`per_user_queued_resources.default.europe-west4-a` is 300' in a
               for a in alerts)


def test_zone_without_cap_is_reported_unmapped():
    result = check_lib.check(_quota({}), {}, {
        'rows': ROWS,
        'errors': []
    }, ['us-central2-b'])
    assert result['queued']['us-central2-b']['status'] == 'unmapped'
    assert result['alerts'] == []
