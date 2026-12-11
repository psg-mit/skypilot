// The page reads the report and the caller's role through the connector, so
// the connector is where a fixed report and role go in. CodeMirror does not
// render under jsdom, so the editor is a textarea with the same props.
jest.mock('@/data/connectors/tpu-quota', () => ({
  __esModule: true,
  getTpuQuota: jest.fn(),
  isAdminUser: jest.fn(),
  updateTpuQuota: jest.fn(),
}));
jest.mock('@/components/ui/yaml-editor', () => ({
  __esModule: true,
  YamlEditor: ({ value, onChange, disabled }) => (
    <textarea
      aria-label="quota file"
      value={value}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value)}
    />
  ),
}));

import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  getTpuQuota,
  isAdminUser,
  updateTpuQuota,
} from '@/data/connectors/tpu-quota';
import {
  TpuQuota,
  describeKey,
  formatQueuedUsers,
  formatReclaiming,
  usageFraction,
  visibleGcpRows,
} from '@/components/tpu-quota';

const FILE = 'unit: chips\npool:\n  v4-spot: 128\n';

const report = (overrides = {}) => ({
  path: '/home/skypilot/.sky/tpu_quota.yaml',
  content: FILE,
  sha256: 'abc',
  error: null,
  unit: 'chips',
  pool: [
    {
      key: 'v4-spot',
      pool: 128,
      used: 96,
      default_share: 32,
      users: { alice: 64, bob: 32 },
    },
  ],
  per_user: { default: { 'v4-spot': 32 }, alice: { 'v4-spot': 64 } },
  per_user_queued_resources: {
    default: { default: 12 },
    alice: { 'us-central2-b': 25 },
  },
  usage_by_user: {},
  usage_error: null,
  queued_resources: [
    {
      zone: 'us-central2-b',
      limit: 50,
      default_user_limit: 12,
      used: 50,
      unowned: 48,
      users: { alice: { used: 2, limit: 25 } },
      reclaiming: { w7: { user: 'bob', for_user: 'alice', count: 1 } },
      error: null,
    },
  ],
  gcp: {
    rows: [
      {
        service: 'tpu.googleapis.com',
        metric: 'tpu-v4s-pod-preemptible',
        display_name: 'Preemptible TPU-V4 pod cores',
        scope: 'us-central2-b',
        limit: 256,
        default_limit: null,
        checked_for: ['v4-spot'],
      },
      {
        service: 'tpu.googleapis.com',
        metric: 'tpu-v3s',
        display_name: 'TPU-V3 cores in use by TPU API',
        scope: 'each zone',
        limit: 160,
        default_limit: 160,
        checked_for: [],
      },
    ],
    errors: ['compute.googleapis.com: permission denied'],
  },
  checks: {
    pool: {
      'v4-spot': {
        key: 'v4-spot',
        skypilot_limit: 128,
        api: 'tpu',
        location: 'us-central2-b',
        metrics: ['tpu-v4s-pod-preemptible'],
        bounds: [
          {
            metric: 'tpu-v4s-pod-preemptible',
            scope: 'us-central2-b',
            limit: 256,
            unit: 'TensorCores',
          },
        ],
        gcp_limit: 128,
        status: 'ok',
        message: '',
      },
    },
    queued: {
      'us-central2-b': {
        zone: 'us-central2-b',
        skypilot_limit: 50,
        gcp_limit: 50,
        status: 'ok',
        message: '',
      },
    },
    alerts: [],
  },
  ...overrides,
});

beforeEach(() => {
  jest.clearAllMocks();
});

test('describeKey splits the tier off a pool key', () => {
  expect(describeKey('v4-spot')).toEqual({ family: 'v4', tier: 'spot' });
  expect(describeKey('v5p')).toEqual({ family: 'v5p', tier: 'on-demand' });
});

test('usageFraction clamps and handles unknowns', () => {
  expect(usageFraction(64, 128)).toBe(0.5);
  expect(usageFraction(200, 128)).toBe(1);
  expect(usageFraction(null, 128)).toBeNull();
  expect(usageFraction(4, null)).toBeNull();
});

test('formatReclaiming names each borrowed cluster being reclaimed', () => {
  expect(
    formatReclaiming({ w7: { user: 'alice', for_user: 'carol', count: 1 } })
  ).toBe('Reclaiming w7 (alice, for carol)');
  expect(formatReclaiming({})).toBe('');
});

test('formatQueuedUsers lists shares and requests no cluster owns', () => {
  expect(
    formatQueuedUsers(
      { a: { used: 2, limit: 25 }, b: { used: 1, limit: null } },
      3
    )
  ).toBe('a: 2/25, b: 1, no live cluster: 3');
  expect(formatQueuedUsers({}, 0)).toBe('-');
});

test('visibleGcpRows keeps the checked rows unless all are asked for', () => {
  const rows = [
    { metric: 'a', checked_for: ['v4'] },
    { metric: 'b', checked_for: [] },
  ];
  expect(visibleGcpRows(rows, false).map((r) => r.metric)).toEqual(['a']);
  expect(visibleGcpRows(rows, true).map((r) => r.metric)).toEqual(['a', 'b']);
  // With nothing checked, every row shows.
  expect(visibleGcpRows([rows[1]], false)).toEqual([rows[1]]);
});

test('lists the GCP limit each SkyPilot limit is checked against', async () => {
  getTpuQuota.mockResolvedValue(report());
  isAdminUser.mockResolvedValue(false);
  render(<TpuQuota />);
  await waitFor(() =>
    expect(screen.getByText('TPU API, us-central2-b')).toBeTruthy()
  );
  expect(screen.getAllByText('fits').length).toBe(2);
  expect(screen.queryByRole('alert')).toBeNull();
  // Only the checked GCP row shows until all are asked for.
  expect(screen.queryByText('TPU-V3 cores in use by TPU API')).toBeNull();
  fireEvent.click(screen.getByText('Show all'));
  expect(screen.getByText('TPU-V3 cores in use by TPU API')).toBeTruthy();
});

test('alerts when the SkyPilot quota exceeds the GCP quota', async () => {
  const message =
    '`pool.v4-spot` is 512 chips, more than GCP grants through the tpu API in us-central2-b (128 chips).';
  const base = report();
  getTpuQuota.mockResolvedValue(
    report({
      checks: {
        ...base.checks,
        pool: {
          'v4-spot': {
            ...base.checks.pool['v4-spot'],
            skypilot_limit: 512,
            status: 'over',
            message,
          },
        },
        alerts: [message],
      },
    })
  );
  isAdminUser.mockResolvedValue(false);
  render(<TpuQuota />);
  const alert = await screen.findByRole('alert');
  expect(alert.textContent).toContain(
    'The SkyPilot quota is not satisfiable by the GCP quota'
  );
  expect(alert.textContent).toContain(message);
  expect(screen.getByText('exceeded')).toBeTruthy();
});

test('shows the quota, zones and GCP limits read-only for a non-admin', async () => {
  getTpuQuota.mockResolvedValue(report());
  isAdminUser.mockResolvedValue(false);
  render(<TpuQuota />);
  await waitFor(() =>
    expect(screen.getByText('alice: 64, bob: 32')).toBeTruthy()
  );
  expect(screen.getByText('96 / 128 chips')).toBeTruthy();
  expect(
    screen.getByText('us-central2-b', { selector: 'td.font-mono' })
  ).toBeTruthy();
  expect(screen.getByText('50 / 50')).toBeTruthy();
  expect(screen.getByText('Reclaiming w7 (bob, for alice)')).toBeTruthy();
  expect(screen.getByText(/Reclaiming is off/)).toBeTruthy();
  expect(screen.getByText('alice: 2/25, no live cluster: 48')).toBeTruthy();
  expect(screen.getByText('queued requests, us-central2-b')).toBeTruthy();
  expect(screen.getByText('Preemptible TPU-V4 pod cores')).toBeTruthy();
  // The SkyPilot quota names the GCP limit that decides its check.
  expect(
    screen.getByText(
      (_, el) =>
        el.tagName === 'DIV' &&
        el.textContent ===
          'tpu-v4s-pod-preemptible in us-central2-b: 256 TensorCores'
    )
  ).toBeTruthy();
  expect(screen.queryByText('Checked for')).toBeNull();
  expect(
    screen.getByText('compute.googleapis.com: permission denied')
  ).toBeTruthy();
  expect(screen.getByLabelText('quota file').disabled).toBe(true);
  expect(screen.getByText('Only admins can edit the quota.')).toBeTruthy();
  expect(screen.queryByText('Save')).toBeNull();
});

test('an admin saves an edit with the hash of the loaded file', async () => {
  getTpuQuota.mockResolvedValue(report());
  isAdminUser.mockResolvedValue(true);
  const edited = 'unit: chips\npool:\n  v4-spot: 96\n';
  updateTpuQuota.mockResolvedValue(report({ content: edited, sha256: 'def' }));
  render(<TpuQuota />);
  const editor = await screen.findByLabelText('quota file');
  expect(editor.disabled).toBe(false);
  fireEvent.change(editor, { target: { value: edited } });
  fireEvent.click(screen.getByText('Save'));
  await waitFor(() =>
    expect(updateTpuQuota).toHaveBeenCalledWith(edited, 'abc')
  );
  await waitFor(() =>
    expect(
      screen.getByText('Saved. The policy applies it to the next launch.')
    ).toBeTruthy()
  );
});

test('a rejected save keeps the edit and shows the error', async () => {
  getTpuQuota.mockResolvedValue(report());
  isAdminUser.mockResolvedValue(true);
  updateTpuQuota.mockRejectedValue(
    new Error('The quota file changed since it was loaded.')
  );
  render(<TpuQuota />);
  const editor = await screen.findByLabelText('quota file');
  fireEvent.change(editor, { target: { value: 'pool: {v4: 1}\n' } });
  fireEvent.click(screen.getByText('Save'));
  await waitFor(() =>
    expect(
      screen.getByText(/The quota file changed since it was loaded/)
    ).toBeTruthy()
  );
  expect(screen.getByLabelText('quota file').value).toBe('pool: {v4: 1}\n');
});

test('a missing file shows the policy note', async () => {
  getTpuQuota.mockResolvedValue(
    report({
      content: null,
      sha256: null,
      pool: [],
      error: 'tpu_quota.yaml does not exist; the policy admits every launch.',
    })
  );
  isAdminUser.mockResolvedValue(false);
  render(<TpuQuota />);
  await waitFor(() =>
    expect(screen.getByText(/the policy admits every launch/)).toBeTruthy()
  );
  expect(screen.getByText('No pool limits are set.')).toBeTruthy();
});
