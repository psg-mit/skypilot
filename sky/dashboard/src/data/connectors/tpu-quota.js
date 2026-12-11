import { apiClient } from '@/data/connectors/client';

// The TPU quota report of `sky.policies.tpu_quota_report.quota_report`: the
// quota file, the usage the policy counts against it, the queued-resource
// requests of each zone and the GCP quota limits for TPUs.
export async function getTpuQuota() {
  return await apiClient.fetch('/tpu_quota', {}, 'GET');
}

// Replaces the quota file. `expectedSha256` is the hash of the file as it was
// loaded; the server refuses the update if the file has changed since.
// Resolves to the new report.
export async function updateTpuQuota(content, expectedSha256) {
  try {
    return await apiClient.fetch('/tpu_quota/update', {
      content,
      expected_sha256: expectedSha256,
    });
  } catch (error) {
    throw new Error(serverReason(error.message));
  }
}

// apiClient.fetch wraps the server's reason in its own context
// ('Error in apiClient.fetch for ...: ... error: <reason>'); the reason is
// what an editor acts on.
export function serverReason(message) {
  const marker = 'error: ';
  const at = (message || '').lastIndexOf(marker);
  return at < 0 ? message : message.slice(at + marker.length);
}

export async function isAdminUser() {
  try {
    const response = await apiClient.get('/users/role');
    if (!response.ok) return false;
    const data = await response.json();
    return data.role === 'admin';
  } catch {
    return false;
  }
}
