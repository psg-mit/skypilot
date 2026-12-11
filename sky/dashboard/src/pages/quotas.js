import React from 'react';
import Head from 'next/head';
import dynamic from 'next/dynamic';

const TpuQuota = dynamic(
  () => import('@/components/tpu-quota').then((mod) => mod.TpuQuota),
  { ssr: false }
);

export default function QuotasPage() {
  return (
    <>
      <Head>
        <title>Quotas | SkyPilot Dashboard</title>
      </Head>
      <TpuQuota />
    </>
  );
}
