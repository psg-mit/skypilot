"""REST API for the TPU quota of ``sky.policies.tpu_quota``.

``GET /tpu_quota`` returns ``tpu_quota_report.quota_report()``; ``POST
/tpu_quota/update`` replaces the quota file and is blocked for the user role
(``sky.users.rbac``), so only admins can change the quota.
"""
import fastapi

from sky.policies import tpu_quota_report
from sky.server.requests import executor
from sky.server.requests import payloads
from sky.server.requests import request_names
from sky.server.requests import requests as api_requests

router = fastapi.APIRouter()


@router.get('')
async def get_quota(request: fastapi.Request) -> None:
    """Gets the TPU quota, its usage and the GCP quota limits for TPUs."""
    await executor.schedule_request_async(
        request_id=request.state.request_id,
        request_name=request_names.RequestName.TPU_QUOTA_GET,
        request_body=payloads.TPUQuotaGetBody(),
        func=tpu_quota_report.quota_report,
        schedule_type=api_requests.ScheduleType.SHORT,
        auth_user=request.state.auth_user,
    )


@router.post('/update')
async def update_quota(request: fastapi.Request,
                       update_body: payloads.TPUQuotaUpdateBody) -> None:
    """Replaces the TPU quota file."""
    await executor.schedule_request_async(
        request_id=request.state.request_id,
        request_name=request_names.RequestName.TPU_QUOTA_UPDATE,
        request_body=update_body,
        func=tpu_quota_report.update_quota_file,
        schedule_type=api_requests.ScheduleType.SHORT,
        auth_user=request.state.auth_user,
    )
