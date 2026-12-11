"""Tests for applying the API server's admin policy to controller launches."""
# pylint: disable=redefined-outer-name
import pytest

import sky
from sky import admin_policy
from sky.server.requests import request_names
from sky.utils import admin_policy_utils
from sky.utils import common_utils
from sky.utils import config_utils

_APPLIED = []


class OptedIn(admin_policy.AdminPolicy):
    applies_to_controller_launches = True

    @classmethod
    def validate_and_mutate(cls, user_request):
        _APPLIED.append(('opted-in', user_request.request_name))
        return admin_policy.MutatedUserRequest(user_request.task,
                                               user_request.skypilot_config)


class NotOptedIn(admin_policy.AdminPolicy):

    @classmethod
    def validate_and_mutate(cls, user_request):
        _APPLIED.append(('not-opted-in', user_request.request_name))
        return admin_policy.MutatedUserRequest(user_request.task,
                                               user_request.skypilot_config)


@pytest.fixture
def server(monkeypatch):
    """The API server's config names `policy`; the request's names none, as
    a controller's launch does."""
    _APPLIED.clear()

    def configure(policy):
        server_config = config_utils.Config.from_dict(
            {'admin_policy': f'{__name__}.{policy}'})
        monkeypatch.setattr(sky.skypilot_config, 'get_server_config',
                            lambda: server_config)
        monkeypatch.setattr(sky.skypilot_config,
                            'get_nested',
                            lambda keys, default=None, **kw: default)
        monkeypatch.setattr(common_utils, 'is_in_request_context', lambda: True)
        monkeypatch.setattr(common_utils, 'get_current_user',
                            lambda: sky.models.User(id='a', name='alice'))

    return configure


def _apply(request_name, at_client_side=False):
    task = sky.Task(run='echo')
    admin_policy_utils.apply(task, request_name, at_client_side=at_client_side)


@pytest.mark.parametrize('request_name', [
    request_names.AdminPolicyRequestName.JOBS_LAUNCH_CLUSTER,
    request_names.AdminPolicyRequestName.SERVE_LAUNCH_REPLICA,
])
def test_opted_in_policy_applies_to_controller_launches(server, request_name):
    server('OptedIn')
    _apply(request_name)
    assert _APPLIED == [('opted-in', request_name)]


def test_policy_not_opted_in_is_not_applied(server):
    server('NotOptedIn')
    _apply(request_names.AdminPolicyRequestName.JOBS_LAUNCH_CLUSTER)
    assert not _APPLIED


def test_other_requests_and_client_side_are_unchanged(server):
    server('OptedIn')
    # A user's request carries the server config already; with none named in
    # the request's config, it is not gated through this path.
    _apply(request_names.AdminPolicyRequestName.CLUSTER_LAUNCH)
    _apply(request_names.AdminPolicyRequestName.JOBS_LAUNCH_CLUSTER,
           at_client_side=True)
    assert not _APPLIED


def test_outside_request_context_is_unchanged(server, monkeypatch):
    server('OptedIn')
    monkeypatch.setattr(common_utils, 'is_in_request_context', lambda: False)
    _apply(request_names.AdminPolicyRequestName.SERVE_LAUNCH_REPLICA)
    assert not _APPLIED


def test_tpu_quota_policy_opts_in():
    # pylint: disable=import-outside-toplevel
    from sky.policies import tpu_quota
    assert tpu_quota.TPUQuotaPolicy.applies_to_controller_launches
    assert not admin_policy.AdminPolicy.applies_to_controller_launches
