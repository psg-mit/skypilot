// A pool worker whose launch the TPU quota policy holds is reported as
// PROVISIONING with a `quota_hold` reason; the pool page shows it as
// OVER_QUOTA, which needs a style of its own rather than the gray default.
import { getStatusStyle } from '@/components/elements/StatusBadge';

describe('getStatusStyle', () => {
  test('styles OVER_QUOTA apart from PROVISIONING and the default', () => {
    const overQuota = getStatusStyle('OVER_QUOTA');
    expect(overQuota).toBe('bg-amber-50 text-amber-700');
    expect(overQuota).not.toBe(getStatusStyle('PROVISIONING'));
    expect(overQuota).not.toBe(getStatusStyle('NOT_A_STATUS'));
  });
});
