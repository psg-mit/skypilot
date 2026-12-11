jest.mock('@/data/connectors/client', () => ({
  __esModule: true,
  apiClient: { fetch: jest.fn(), get: jest.fn() },
}));

import { apiClient } from '@/data/connectors/client';
import { serverReason, updateTpuQuota } from '@/data/connectors/tpu-quota';

const WRAPPED =
  'Error in apiClient.fetch for /tpu_quota/update: Error: API request to ' +
  'get /tpu_quota/update result failed with status 500, error: The quota ' +
  'file changed since it was loaded. Reload it and apply the edit again.';

test('serverReason keeps only the reason the server gave', () => {
  expect(serverReason(WRAPPED)).toBe(
    'The quota file changed since it was loaded. Reload it and apply the edit again.'
  );
  expect(serverReason('no marker here')).toBe('no marker here');
});

test('updateTpuQuota sends the hash and rethrows the server reason', async () => {
  apiClient.fetch.mockResolvedValueOnce({ content: 'x' });
  await expect(updateTpuQuota('pool: {}', 'abc')).resolves.toEqual({
    content: 'x',
  });
  expect(apiClient.fetch).toHaveBeenCalledWith('/tpu_quota/update', {
    content: 'pool: {}',
    expected_sha256: 'abc',
  });
  apiClient.fetch.mockRejectedValueOnce(new Error(WRAPPED));
  await expect(updateTpuQuota('pool: {}', 'abc')).rejects.toThrow(
    /^The quota file changed since it was loaded/
  );
});
