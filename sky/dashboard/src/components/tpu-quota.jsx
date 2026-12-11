'use client';

import React, { useCallback, useEffect, useState } from 'react';
import PropTypes from 'prop-types';
import { CircularProgress } from '@mui/material';
import { RotateCwIcon, SaveIcon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { YamlEditor } from '@/components/ui/yaml-editor';
import { ErrorDisplay } from '@/components/elements/ErrorDisplay';
import {
  getTpuQuota,
  isAdminUser,
  updateTpuQuota,
} from '@/data/connectors/tpu-quota';

const SPOT_SUFFIX = '-spot';

// A pool key names a TPU family for on-demand slices and `<family>-spot` for
// spot slices (sky.policies.tpu_quota).
export function describeKey(key) {
  if (key.endsWith(SPOT_SUFFIX)) {
    return { family: key.slice(0, -SPOT_SUFFIX.length), tier: 'spot' };
  }
  return { family: key, tier: 'on-demand' };
}

// The fraction of a limit in use, clamped to [0, 1]; null when unknown.
export function usageFraction(used, limit) {
  if (used === null || used === undefined || !limit) return null;
  return Math.min(1, Math.max(0, used / limit));
}

function UsageBar({ used, limit, unit }) {
  const fraction = usageFraction(used, limit);
  let color = 'bg-green-500';
  if (fraction !== null && fraction >= 1) color = 'bg-red-500';
  else if (fraction !== null && fraction >= 0.8) color = 'bg-yellow-500';
  return (
    <div className="min-w-[10rem]">
      <div className="text-sm text-gray-700">
        {used === null || used === undefined ? '-' : used} /{' '}
        {limit === null || limit === undefined ? 'no limit' : limit}
        {unit ? ` ${unit}` : ''}
      </div>
      {fraction !== null && (
        <div className="h-1.5 w-full rounded bg-gray-200 mt-1">
          <div
            className={`h-1.5 rounded ${color}`}
            style={{ width: `${Math.round(fraction * 100)}%` }}
          />
        </div>
      )}
    </div>
  );
}

UsageBar.propTypes = {
  used: PropTypes.number,
  limit: PropTypes.number,
  unit: PropTypes.string,
};

function SectionCard({ title, description, children }) {
  return (
    <Card className="mb-6">
      <CardHeader>
        <CardTitle className="text-base">{title}</CardTitle>
        {description && (
          <p className="text-sm text-gray-500 mt-1">{description}</p>
        )}
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  );
}

SectionCard.propTypes = {
  title: PropTypes.string.isRequired,
  description: PropTypes.node,
  children: PropTypes.node,
};

const API_NAMES = { tpu: 'TPU API', compute: 'Compute Engine' };

// The GCP limit a SkyPilot limit was checked against, and whether it fits.
function GcpLimitCell({ check, unit }) {
  if (!check) return <span className="text-sm text-gray-400">-</span>;
  if (check.status === 'unmapped') {
    return (
      <span className="text-sm text-gray-500" title={check.message}>
        not mapped
      </span>
    );
  }
  const where = check.api
    ? `${API_NAMES[check.api] || check.api}, ${check.location}`
    : '';
  if (check.status === 'unknown') {
    return (
      <div className="text-sm text-yellow-700" title={check.message}>
        unknown
        {where && <div className="text-xs text-gray-500">{where}</div>}
      </div>
    );
  }
  const over = check.status === 'over';
  return (
    <div title={check.message || undefined}>
      <span className={over ? 'text-red-700 font-medium' : 'text-gray-800'}>
        {check.gcp_limit}
        {unit ? ` ${unit}` : ''}
      </span>
      <span
        className={`ml-2 rounded px-1.5 py-0.5 text-xs ${
          over ? 'bg-red-100 text-red-700' : 'bg-green-100 text-green-700'
        }`}
      >
        {over ? 'exceeded' : 'fits'}
      </span>
      {where && <div className="text-xs text-gray-500">{where}</div>}
      <GcpBounds check={check} />
    </div>
  );
}

// The GCP limit that decides a check: of the zone, region and project limits
// that bound a location, the smallest, in GCP's own unit.
function GcpBounds({ check }) {
  const bounds = check.bounds || [];
  if (bounds.length === 0) {
    return check.metrics && check.metrics.length > 0 ? (
      <div className="text-xs text-gray-400 font-mono">
        {check.metrics.join(' + ')}
      </div>
    ) : null;
  }
  return bounds.map((bound) => (
    <div
      key={`${bound.metric}/${bound.scope}`}
      className="text-xs text-gray-400"
    >
      <span className="font-mono">{bound.metric}</span> in {bound.scope}:{' '}
      {bound.limit} {bound.unit}
    </div>
  ));
}

GcpBounds.propTypes = { check: PropTypes.object };

GcpLimitCell.propTypes = { check: PropTypes.object, unit: PropTypes.string };

function PoolTable({ report }) {
  const rows = report.pool || [];
  const checks = (report.checks && report.checks.pool) || {};
  if (rows.length === 0) {
    return <p className="text-sm text-gray-500">No pool limits are set.</p>;
  }
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Family</TableHead>
          <TableHead>Tier</TableHead>
          <TableHead>Used / lab-wide limit</TableHead>
          <TableHead>GCP limit</TableHead>
          <TableHead>Default per-user share</TableHead>
          <TableHead>Usage by user</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => {
          const { family, tier } = describeKey(row.key);
          const users = Object.entries(row.users || {});
          return (
            <TableRow key={row.key}>
              <TableCell className="font-mono">{family}</TableCell>
              <TableCell>{tier}</TableCell>
              <TableCell>
                <UsageBar used={row.used} limit={row.pool} unit={report.unit} />
              </TableCell>
              <TableCell>
                <GcpLimitCell check={checks[row.key]} unit="chips" />
              </TableCell>
              <TableCell>
                {row.default_share === null || row.default_share === undefined
                  ? 'the lab-wide limit'
                  : row.default_share}
              </TableCell>
              <TableCell className="text-sm">
                {users.length === 0
                  ? '-'
                  : users.map(([user, used]) => `${user}: ${used}`).join(', ')}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

PoolTable.propTypes = { report: PropTypes.object.isRequired };

function OverridesTable({ perUser, perUserQueued }) {
  const rows = [];
  Object.entries(perUser || {}).forEach(([user, limits]) => {
    if (user === 'default') return;
    Object.entries(limits || {}).forEach(([key, limit]) => {
      rows.push({ user, key, limit });
    });
  });
  Object.entries(perUserQueued || {}).forEach(([user, limits]) => {
    if (user === 'default') return;
    Object.entries(limits || {}).forEach(([zone, limit]) => {
      rows.push({
        user,
        key: `queued requests, ${zone === 'default' ? 'any zone' : zone}`,
        limit,
      });
    });
  });
  if (rows.length === 0) {
    return (
      <p className="text-sm text-gray-500">Every user has the default share.</p>
    );
  }
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>User</TableHead>
          <TableHead>Limit on</TableHead>
          <TableHead>Share</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => (
          <TableRow key={`${row.user}/${row.key}`}>
            <TableCell>{row.user}</TableCell>
            <TableCell className="font-mono">{row.key}</TableCell>
            <TableCell>{row.limit}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

OverridesTable.propTypes = {
  perUser: PropTypes.object,
  perUserQueued: PropTypes.object,
};

// 'alice: 2/25, bob: 1/12, no live cluster: 48' -- each user's requests
// against their share, then the requests no live cluster owns.
export function formatQueuedUsers(users, unowned) {
  const parts = Object.entries(users || {}).map(([user, entry]) =>
    entry.limit === null || entry.limit === undefined
      ? `${user}: ${entry.used}`
      : `${user}: ${entry.used}/${entry.limit}`
  );
  if (unowned) parts.push(`no live cluster: ${unowned}`);
  return parts.length === 0 ? '-' : parts.join(', ');
}

// 'Reclaiming w7 (alice, for carol)' -- borrowed clusters being torn down
// for users within their share; empty when there are none.
export function formatReclaiming(reclaiming) {
  const parts = Object.entries(reclaiming || {}).map(
    ([cluster, entry]) => `${cluster} (${entry.user}, for ${entry.for_user})`
  );
  return parts.length === 0 ? '' : `Reclaiming ${parts.join(', ')}`;
}

function QueuedTable({ rows, checks }) {
  if (!rows || rows.length === 0) {
    return (
      <p className="text-sm text-gray-500">
        No zone is named in the quota file or holds a queued-resource cluster.
      </p>
    );
  }
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Zone</TableHead>
          <TableHead>Requests / zone limit</TableHead>
          <TableHead>GCP limit</TableHead>
          <TableHead>Default per-user share</TableHead>
          <TableHead>Requests by user</TableHead>
          <TableHead>Note</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => (
          <TableRow key={row.zone}>
            <TableCell className="font-mono">{row.zone}</TableCell>
            <TableCell>
              <UsageBar used={row.used} limit={row.limit} />
            </TableCell>
            <TableCell>
              <GcpLimitCell check={(checks || {})[row.zone]} />
            </TableCell>
            <TableCell>
              {row.default_user_limit === null ||
              row.default_user_limit === undefined
                ? 'none'
                : row.default_user_limit}
            </TableCell>
            <TableCell className="text-sm">
              {formatQueuedUsers(row.users, row.unowned)}
            </TableCell>
            <TableCell className="text-sm text-gray-600">
              {row.error ||
                formatReclaiming(row.reclaiming) ||
                (row.limit === null || row.limit === undefined
                  ? 'Not governed'
                  : '')}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

QueuedTable.propTypes = { rows: PropTypes.array, checks: PropTypes.object };

// The GCP rows to list: by default only those a SkyPilot limit is checked
// against, unless none is.
export function visibleGcpRows(rows, showAll) {
  const checked = (rows || []).filter(
    (row) => row.checked_for && row.checked_for.length > 0
  );
  return showAll || checked.length === 0 ? rows || [] : checked;
}

function GcpTable({ gcp }) {
  const [showAll, setShowAll] = useState(false);
  const allRows = (gcp && gcp.rows) || [];
  const errors = (gcp && gcp.errors) || [];
  const rows = visibleGcpRows(allRows, showAll);
  return (
    <>
      {gcp && gcp.fetched_at && (
        <p className="text-xs text-gray-500 mb-2">
          Read from GCP at{' '}
          {new Date(gcp.fetched_at * 1000).toLocaleTimeString()}; the server
          reuses a read for 10 minutes.
        </p>
      )}
      {errors.map((error) => (
        <p key={error} className="text-sm text-red-600 mb-2">
          {error}
        </p>
      ))}
      {allRows.length > rows.length || showAll ? (
        <div className="flex justify-between items-center mb-2">
          <span className="text-sm text-gray-500">
            {showAll
              ? `All ${allRows.length} GCP TPU quotas.`
              : `${rows.length} of ${allRows.length} GCP TPU quotas: the ones the SkyPilot limits are checked against.`}
          </span>
          <button
            className="text-sm text-sky-blue hover:text-sky-blue-bright"
            onClick={() => setShowAll(!showAll)}
          >
            {showAll ? 'Show checked only' : 'Show all'}
          </button>
        </div>
      ) : null}
      {rows.length === 0 ? (
        <p className="text-sm text-gray-500">No GCP TPU quota was read.</p>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Service</TableHead>
              <TableHead>Quota</TableHead>
              <TableHead>Applies to</TableHead>
              <TableHead>Limit</TableHead>
              <TableHead>Default</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row) => (
              <TableRow key={`${row.service}/${row.metric}/${row.scope}`}>
                <TableCell className="text-sm">{row.service}</TableCell>
                <TableCell>
                  <div className="text-sm">{row.display_name}</div>
                  <div className="text-xs text-gray-500 font-mono">
                    {row.metric}
                  </div>
                </TableCell>
                <TableCell className="text-sm">{row.scope}</TableCell>
                <TableCell>{row.limit}</TableCell>
                <TableCell className="text-sm text-gray-500">
                  {row.default_limit === null || row.default_limit === undefined
                    ? '-'
                    : row.default_limit}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </>
  );
}

GcpTable.propTypes = { gcp: PropTypes.object };

function QuotaFileEditor({ report, isAdmin, onSaved }) {
  const [value, setValue] = useState(report.content || '');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    setValue(report.content || '');
  }, [report.content]);

  const dirty = value !== (report.content || '');

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    setSaved(false);
    try {
      const updated = await updateTpuQuota(value, report.sha256);
      onSaved(updated);
      setSaved(true);
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <>
      <ErrorDisplay
        error={error}
        title="Save failed"
        onDismiss={() => setError(null)}
      />
      {saved && !dirty && (
        <p className="text-sm text-green-700 mb-2">
          Saved. The policy applies it to the next launch.
        </p>
      )}
      <YamlEditor
        value={value}
        onChange={(v) => {
          setValue(v);
          setSaved(false);
        }}
        disabled={!isAdmin}
        height="420px"
      />
      {isAdmin ? (
        <div className="flex justify-end space-x-3 pt-3">
          <Button
            variant="outline"
            disabled={!dirty || saving}
            onClick={() => setValue(report.content || '')}
          >
            Discard changes
          </Button>
          <Button disabled={!dirty || saving} onClick={handleSave}>
            {saving ? (
              <CircularProgress size={14} className="mr-2" />
            ) : (
              <SaveIcon className="w-4 h-4 mr-2" />
            )}
            Save
          </Button>
        </div>
      ) : (
        <p className="text-sm text-gray-500 pt-3">
          Only admins can edit the quota.
        </p>
      )}
    </>
  );
}

QuotaFileEditor.propTypes = {
  report: PropTypes.object.isRequired,
  isAdmin: PropTypes.bool.isRequired,
  onSaved: PropTypes.func.isRequired,
};

// Every SkyPilot limit that GCP cannot satisfy, or that exceeds the limit it
// is a share of.
export function UnsatAlert({ alerts }) {
  if (!alerts || alerts.length === 0) return null;
  return (
    <div
      role="alert"
      className="bg-red-50 border border-red-300 rounded-md p-3 mb-4 text-sm text-red-800"
    >
      <div className="font-medium mb-1">
        The SkyPilot quota is not satisfiable by the GCP quota
      </div>
      <ul className="list-disc pl-5 space-y-0.5">
        {alerts.map((alert) => (
          <li key={alert}>{alert}</li>
        ))}
      </ul>
    </div>
  );
}

UnsatAlert.propTypes = { alerts: PropTypes.array };

export function TpuQuota() {
  const [report, setReport] = useState(null);
  const [isAdmin, setIsAdmin] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [data, admin] = await Promise.all([getTpuQuota(), isAdminUser()]);
      setReport(data);
      setIsAdmin(admin);
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return (
    <div>
      <div className="flex items-center justify-between mb-4 h-5">
        <div className="text-base">
          <span className="text-sky-blue leading-none">TPU quota</span>
        </div>
        <div className="flex items-center">
          {loading && (
            <div className="flex items-center mr-2">
              <CircularProgress size={15} className="mt-0" />
              <span className="ml-2 text-gray-500 text-sm">Loading...</span>
            </div>
          )}
          <button
            onClick={refresh}
            disabled={loading}
            className="text-sky-blue hover:text-sky-blue-bright flex items-center"
          >
            <RotateCwIcon className="h-4 w-4 mr-1.5" />
            <span>Refresh</span>
          </button>
        </div>
      </div>
      <ErrorDisplay error={error} title="Failed to load the TPU quota" />
      {report && (
        <>
          {report.error && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-md p-3 mb-4 text-sm text-yellow-800">
              {report.error}
            </div>
          )}
          <UnsatAlert alerts={report.checks && report.checks.alerts} />
          {report.usage_error && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-md p-3 mb-4 text-sm text-yellow-800">
              Usage could not be read: {report.usage_error}
            </div>
          )}
          <SectionCard
            title="SkyPilot quota"
            description={
              <>
                Enforced by the TPU quota admin policy on every TPU launch,
                counted in {report.unit || 'chips'}. A launch over its
                user&apos;s share still runs while the lab-wide limit has room.
              </>
            }
          >
            <PoolTable report={report} />
          </SectionCard>
          <SectionCard title="Per-user overrides">
            <OverridesTable
              perUser={report.per_user}
              perUserQueued={report.per_user_queued_resources}
            />
          </SectionCard>
          <SectionCard
            title="Queued-resource requests"
            description={
              <>
                TPU API requests per zone, waiting or active, spot or on-demand,
                as GCP lists them. A user over their share borrows while the
                zone has room.{' '}
                {report.reclaim_queued_resources
                  ? 'When a user within their share finds the zone full, borrowed requests are reclaimed: waiting ones first, then running pool workers and managed-job clusters, which SkyPilot relaunches into the queue.'
                  : 'Reclaiming is off, so borrowed requests come back only when their clusters end.'}
              </>
            }
          >
            <QueuedTable
              rows={report.queued_resources}
              checks={report.checks && report.checks.queued}
            />
          </SectionCard>
          <SectionCard
            title="GCP quota limits for TPUs"
            description="From the Service Usage API for the TPU API and Compute Engine. The quota file's `gcp` section names the API and location each SkyPilot limit launches through, which picks the limit it is checked against."
          >
            <GcpTable gcp={report.gcp} />
          </SectionCard>
          <SectionCard
            title="Quota file"
            description={<span className="font-mono">{report.path}</span>}
          >
            <QuotaFileEditor
              report={report}
              isAdmin={isAdmin}
              onSaved={setReport}
            />
          </SectionCard>
        </>
      )}
    </div>
  );
}
