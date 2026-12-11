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

function PoolTable({ report }) {
  const rows = report.pool || [];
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

function OverridesTable({ perUser }) {
  const rows = [];
  Object.entries(perUser || {}).forEach(([user, limits]) => {
    if (user === 'default') return;
    Object.entries(limits || {}).forEach(([key, limit]) => {
      rows.push({ user, key, limit });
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
          <TableHead>Key</TableHead>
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

OverridesTable.propTypes = { perUser: PropTypes.object };

function QueuedTable({ rows }) {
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
          <TableHead>Requests / limit</TableHead>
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
            <TableCell className="text-sm text-gray-600">
              {row.error ||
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

QueuedTable.propTypes = { rows: PropTypes.array };

function GcpTable({ gcp }) {
  const rows = (gcp && gcp.rows) || [];
  const errors = (gcp && gcp.errors) || [];
  return (
    <>
      {errors.map((error) => (
        <p key={error} className="text-sm text-red-600 mb-2">
          {error}
        </p>
      ))}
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
            <OverridesTable perUser={report.per_user} />
          </SectionCard>
          <SectionCard
            title="Queued-resource requests"
            description="TPU API requests per zone, waiting or active, spot or on-demand, as GCP lists them."
          >
            <QueuedTable rows={report.queued_resources} />
          </SectionCard>
          <SectionCard
            title="GCP quota limits for TPUs"
            description="From the Service Usage API for the TPU API and Compute Engine. Buckets without a limit are left out."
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
