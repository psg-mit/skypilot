"""Unit tests for pools with per worker type bounds (`pool.worker_types`)."""
import copy
from typing import List, Optional
from unittest import mock

import pytest

import sky
from sky.serve import autoscalers
from sky.serve import constants
from sky.serve import replica_managers
from sky.serve import serve_state
from sky.serve import serve_utils
from sky.serve import service_spec

KEY = constants.POOL_WORKER_TYPE_OVERRIDE_KEY

_TASK_CONFIG = {
    'name': 'mixed-pool',
    'pool': {
        'worker_types': {
            'tpu-v4-8': {
                'min_workers': 0,
                'max_workers': 2
            },
            'tpu-v6e-8': {
                'min_workers': 1,
                'max_workers': 3
            },
        },
    },
    'resources': {
        'use_spot': True,
        'any_of': [
            {
                'accelerators': 'tpu-v4-8',
                'infra': 'gcp/us-central2/us-central2-b',
            },
            {
                'accelerators': 'tpu-v6e-8',
                'infra': 'gcp/europe-west4/europe-west4-a',
            },
        ],
    },
    'run': 'echo setup done',
}


def _spec(worker_types=None, **pool) -> service_spec.SkyServiceSpec:
    pool_config = {
        'worker_types': worker_types or {
            'tpu-v4-8': {
                'min_workers': 0,
                'max_workers': 2
            },
            'tpu-v6e-8': {
                'min_workers': 1,
                'max_workers': 3
            },
        },
        'upscale_delay_seconds': 0,
        'downscale_delay_seconds': 0,
    }
    pool_config.update(pool)
    return service_spec.SkyServiceSpec.from_yaml_config({'pool': pool_config})


# ---------------------------------------------------------------- spec


def test_spec_sums_worker_type_bounds():
    spec = _spec(
        {
            'tpu-v4-8': {
                'workers': 8
            },
            'tpu-v5litepod-32': {
                'min_workers': 0,
                'max_workers': 12
            },
            'tpu-v6e-8': {
                'min_workers': 20,
                'max_workers': 48
            },
        },
        queue_length_threshold=1)
    assert spec.worker_types == {
        'tpu-v4-8': {
            'min_workers': 8,
            'max_workers': 8
        },
        'tpu-v5litepod-32': {
            'min_workers': 0,
            'max_workers': 12
        },
        'tpu-v6e-8': {
            'min_workers': 20,
            'max_workers': 48
        },
    }
    assert (spec.min_replicas, spec.max_replicas) == (28, 68)
    assert spec.queue_length_threshold == 1
    assert spec.autoscaling_policy_str() == (
        'Autoscaling per worker type (tpu-v4-8 8-8, tpu-v5litepod-32 0-12, '
        'tpu-v6e-8 20-48; queue threshold: 1)')


def test_spec_round_trips_through_yaml_config():
    spec = _spec(queue_length_threshold=2)
    config = spec.to_yaml_config()
    assert 'min_workers' not in config['pool']
    assert 'max_workers' not in config['pool']
    again = service_spec.SkyServiceSpec.from_yaml_config(config)
    assert again.worker_types == spec.worker_types
    assert again.queue_length_threshold == 2
    assert (again.min_replicas, again.max_replicas) == (1, 5)


def test_spec_copy_keeps_worker_types():
    spec = _spec()
    assert spec.copy().worker_types == spec.worker_types


@pytest.mark.parametrize('pool,match', [
    ({
        'min_workers': 1
    }, 'together with `worker_types`'),
    ({
        'workers': 1
    }, 'together with `worker_types`'),
])
def test_spec_rejects_pool_level_counts_with_worker_types(pool, match):
    with pytest.raises(ValueError, match=match):
        _spec(**pool)


@pytest.mark.parametrize('bounds,match', [
    ({
        'min_workers': 1
    }, 'needs `workers`'),
    ({
        'workers': 1,
        'max_workers': 2
    }, 'not both'),
    ({
        'min_workers': 3,
        'max_workers': 2
    }, 'must be <='),
])
def test_spec_rejects_bad_worker_type_bounds(bounds, match):
    with pytest.raises(ValueError, match=match):
        _spec({'tpu-v6e-8': bounds})


def test_spec_without_worker_types_is_unchanged():
    spec = service_spec.SkyServiceSpec.from_yaml_config(
        {'pool': {
            'min_workers': 1,
            'max_workers': 4
        }})
    assert spec.worker_types is None
    assert 'worker_types' not in spec.to_yaml_config()['pool']


# ------------------------------------------------------------- matching


def test_worker_type_matches_name_and_optional_count():
    assert serve_utils.worker_type_matches('tpu-v6e-8', {'tpu-v6e-8': 1})
    assert serve_utils.worker_type_matches('TPU-V6E-8', {'tpu-v6e-8': 1})
    assert not serve_utils.worker_type_matches('tpu-v6e-8', {'tpu-v4-8': 1})
    assert serve_utils.worker_type_matches('H100:8', {'H100': 8})
    assert not serve_utils.worker_type_matches('H100:8', {'H100': 4})
    assert not serve_utils.worker_type_matches('tpu-v6e-8', None)


def test_pool_task_validates_worker_types_against_candidates():
    task = sky.Task.from_yaml_config(copy.deepcopy(_TASK_CONFIG))
    serve_utils.validate_service_task(task, pool=True)

    config = copy.deepcopy(_TASK_CONFIG)
    config['pool'] = {
        'worker_types': {
            'tpu-v4-8': {
                'workers': 1
            },
            'tpu-v5litepod-32': {
                'workers': 1
            },
        }
    }
    task = sky.Task.from_yaml_config(config)
    with pytest.raises(ValueError, match="'tpu-v5litepod-32' must match"):
        serve_utils.validate_service_task(task, pool=True)

    config = copy.deepcopy(_TASK_CONFIG)
    config['pool'] = {'worker_types': {'tpu-v4-8': {'workers': 1}}}
    task = sky.Task.from_yaml_config(config)
    with pytest.raises(ValueError, match='must match exactly one key'):
        serve_utils.validate_service_task(task, pool=True)


def test_resources_for_worker_type_picks_its_candidate():
    task = sky.Task.from_yaml_config(copy.deepcopy(_TASK_CONFIG))
    resources = serve_utils.resources_for_worker_type(task.resources,
                                                      'tpu-v6e-8')
    assert resources.accelerators == {'tpu-v6e-8': 1}
    assert resources.zone == 'europe-west4-a'


@pytest.mark.parametrize('resources_str,expected', [
    ('1x[tpu-v6e-8:1][Spot]', ['tpu-v6e-8']),
    ('1x[tpu-v4-8:1, tpu-v6e-8:1][Spot]', ['tpu-v4-8', 'tpu-v6e-8']),
    ('1x[CPU:1+]', ['tpu-v4-8', 'tpu-v6e-8']),
    ('1x[tpu-v5litepod-32:1]', []),
    ('', ['tpu-v4-8', 'tpu-v6e-8']),
])
def test_worker_types_for_job_resources(resources_str, expected):
    assert serve_utils.worker_types_for_job_resources(
        resources_str, ['tpu-v4-8', 'tpu-v6e-8']) == expected


def test_launch_cluster_launches_only_the_worker_type(monkeypatch, tmp_path):
    monkeypatch.setattr(replica_managers.context, 'get', mock.MagicMock)
    launched = []
    monkeypatch.setattr(replica_managers.sdk, 'launch',
                        lambda task, *a, **k: launched.append(task) or 'req')
    monkeypatch.setattr(replica_managers.sdk, 'stream_and_get',
                        lambda *a, **k: None)
    yaml_content = sky.Task.from_yaml_config(
        copy.deepcopy(_TASK_CONFIG)).to_yaml_config()
    replica_managers.launch_cluster(
        1,
        sky.utils.yaml_utils.dump_yaml_str(yaml_content),
        'mixed-pool-1',
        str(tmp_path / 'launch.log'), {}, {},
        resources_override={KEY: 'tpu-v6e-8'})
    assert len(launched) == 1
    (resources,) = list(launched[0].resources)
    assert resources.accelerators == {'tpu-v6e-8': 1}
    assert resources.zone == 'europe-west4-a'
    assert resources.use_spot


# ----------------------------------------------------------- autoscaler


def _replica(replica_id: int,
             worker_type: Optional[str],
             version: int = 1,
             accelerators=None) -> replica_managers.ReplicaInfo:
    info = mock.Mock(spec=replica_managers.ReplicaInfo)
    info.replica_id = replica_id
    info.cluster_name = f'mixed-pool-{replica_id}'
    info.version = version
    info.status = serve_state.ReplicaStatus.READY
    info.is_ready = True
    info.is_terminal = False
    info.resources_override = ({
        KEY: worker_type
    } if worker_type is not None else None)
    handle = mock.Mock()
    handle.launched_resources.accelerators = accelerators
    info.handle.return_value = handle
    return info


def _decide(
    autoscaler, replicas, pending: List[str],
    busy=()) -> List[autoscalers.AutoscalerDecision]:
    with mock.patch.object(autoscalers.managed_job_state,
                           'get_pending_job_resources_by_pool',
                           return_value=pending), \
            mock.patch.object(
                autoscalers.managed_job_state,
                'get_nonterminal_job_ids_by_pool',
                side_effect=lambda pool, cluster_name=None:
                ([1] if cluster_name in busy else [])), \
            mock.patch.object(autoscalers.managed_job_state,
                              'get_nonterminal_job_counts_by_pool',
                              return_value={name: 1 for name in busy}):
        return autoscaler.generate_scaling_decisions(replicas,
                                                     active_versions=[1])


def _ups(decisions) -> List[str]:
    return [
        d.target[KEY]
        for d in decisions
        if d.operator == autoscalers.AutoscalerDecisionOperator.SCALE_UP
    ]


def _downs(decisions) -> List[int]:
    return [
        d.target
        for d in decisions
        if d.operator == autoscalers.AutoscalerDecisionOperator.SCALE_DOWN
    ]


def test_autoscaler_launches_each_type_to_its_minimum():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    assert isinstance(autoscaler, autoscalers.QueueLengthAutoscaler)
    decisions = _decide(autoscaler, [], pending=[])
    assert _ups(decisions) == ['tpu-v6e-8']
    assert autoscaler.worker_type_targets == {'tpu-v4-8': 0, 'tpu-v6e-8': 1}


def test_autoscaler_scales_the_type_the_queue_needs():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    replicas = [_replica(1, 'tpu-v6e-8')]
    # Two v6e jobs wait, over the threshold of 1: v6e grows, v4 does not.
    decisions = _decide(autoscaler,
                        replicas,
                        pending=['1x[tpu-v6e-8:1][Spot]'] * 2)
    assert autoscaler.worker_type_targets == {'tpu-v4-8': 0, 'tpu-v6e-8': 2}
    assert _ups(decisions) == ['tpu-v6e-8']
    assert autoscaler.target_num_replicas == 2


def test_autoscaler_sends_flexible_jobs_to_the_type_with_most_room():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    # v4 has room 2 (0 of 2), v6e has room 2 (1 of 3): the tie goes to v4,
    # the second job to v6e. Each type then has one job, not over the
    # threshold of 1, so neither grows and v4 stays at zero.
    with mock.patch.object(autoscalers.managed_job_state,
                           'get_pending_job_resources_by_pool',
                           return_value=['1x[tpu-v4-8:1, tpu-v6e-8:1]'] * 2):
        assert autoscaler._worker_type_queue_lengths() == {  # pylint: disable=protected-access
            'tpu-v4-8': 1,
            'tpu-v6e-8': 1
        }
    with mock.patch.object(autoscalers.managed_job_state,
                           'get_pending_job_resources_by_pool',
                           return_value=['1x[tpu-v4-8:1, tpu-v6e-8:1]'] * 3):
        assert autoscaler._worker_type_queue_lengths() == {  # pylint: disable=protected-access
            'tpu-v4-8': 2,
            'tpu-v6e-8': 1
        }


def test_autoscaler_scales_down_only_idle_workers_of_the_type():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    autoscaler.worker_type_targets = {'tpu-v4-8': 2, 'tpu-v6e-8': 1}
    replicas = [
        _replica(1, 'tpu-v4-8'),
        _replica(2, 'tpu-v4-8'),
        _replica(3, 'tpu-v6e-8'),
    ]
    # No jobs wait: v4 heads to 0, but worker 1 is busy, so only 2 goes.
    decisions = _decide(autoscaler, replicas, pending=[], busy={'mixed-pool-1'})
    assert autoscaler.worker_type_targets == {'tpu-v4-8': 0, 'tpu-v6e-8': 1}
    assert _ups(decisions) == []
    assert _downs(decisions) == [2]


def test_autoscaler_types_untagged_workers_by_accelerator():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    replicas = [
        _replica(1, None, accelerators={'tpu-v6e-8': 1}),
        _replica(2, None, accelerators={'tpu-v5litepod-32': 1}),
    ]
    decisions = _decide(autoscaler, replicas, pending=[])
    # Worker 1 is the v6e minimum; worker 2 is no type and idle.
    assert _ups(decisions) == []
    assert _downs(decisions) == [2]


def test_update_keeps_targets_within_new_bounds():
    autoscaler = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    autoscaler.worker_type_targets = {'tpu-v4-8': 2, 'tpu-v6e-8': 3}
    new_spec = _spec({
        'tpu-v4-8': {
            'min_workers': 0,
            'max_workers': 1
        },
        'tpu-v6e-8': {
            'min_workers': 1,
            'max_workers': 3
        },
        'tpu-v5litepod-32': {
            'min_workers': 1,
            'max_workers': 2
        },
    })
    with mock.patch.object(autoscalers.managed_job_state,
                           'get_pending_job_resources_by_pool',
                           return_value=['1x[tpu-v6e-8:1]'] * 5):
        autoscaler.update_version(2, new_spec, serve_utils.UpdateMode.ROLLING)
    # v4 is clipped to its new max and has no jobs; v6e keeps 3 with jobs
    # waiting; v5e is new and starts at its minimum.
    assert autoscaler.worker_type_targets == {
        'tpu-v4-8': 0,
        'tpu-v6e-8': 3,
        'tpu-v5litepod-32': 1,
    }
    assert autoscaler.target_num_replicas == 4


def test_dynamic_states_carry_worker_type_targets():
    old = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    old.worker_type_targets = {'tpu-v4-8': 2, 'tpu-v6e-8': 3}
    new = autoscalers.Autoscaler.from_spec('mixed-pool', _spec())
    new.load_dynamic_states(old.dump_dynamic_states())
    assert new.worker_type_targets == {'tpu-v4-8': 2, 'tpu-v6e-8': 3}
    assert new.target_num_replicas == 5
