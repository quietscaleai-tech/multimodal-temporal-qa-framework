import { useMemo, useState } from 'react';
import { Copy, Check } from 'lucide-react';
import { sampleBatch, type ClipPayload } from '../qaEngine';

interface SamplerViewProps {
  clips: ClipPayload[];
}

export function SamplerView({ clips }: SamplerViewProps) {
  const [highRiskRate, setHighRiskRate] = useState(0.28);
  const [baselineRate, setBaselineRate] = useState(0.1);
  const [seed, setSeed] = useState(42);
  const [copied, setCopied] = useState(false);

  const manifest = useMemo(
    () =>
      sampleBatch(
        clips,
        {
          first_n_mandatory: 10,
          baseline_rate: baselineRate,
          high_risk_rate: highRiskRate,
          heavy_occlusion_threshold: 0.25,
          rare_classes: ['syringe_draw', 'pipette_dispense', 'emergency_stop'],
          seed,
        },
        'batch_2026_11',
        '2.4.0'
      ),
    [clips, highRiskRate, baselineRate, seed]
  );

  const handleCopyManifest = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(manifest, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Sampling Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Risk-Stratified QA Batch Sampler
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              100% of first 10 clips · 25%–30% high-risk slice oversampling · 10%
              random baseline
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyManifest}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md cursor-pointer whitespace-nowrap shrink-0"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5" aria-hidden="true" />
                Copied Manifest JSON
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                Copy Manifest JSON
              </>
            )}
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-4">
          <div>
            <label
              htmlFor="hr-rate-input"
              className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5"
            >
              <span>High-Risk Oversample Rate</span>
              <span className="font-mono tabular-nums text-slate-900">
                {(highRiskRate * 100).toFixed(0)}%
              </span>
            </label>
            <input
              id="hr-rate-input"
              type="range"
              min={0.25}
              max={0.3}
              step={0.01}
              value={highRiskRate}
              onChange={(e) => setHighRiskRate(Number(e.target.value))}
              className="w-full accent-blue-700 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] text-slate-500 font-mono tabular-nums">
              <span>25% min</span>
              <span>30% max</span>
            </div>
          </div>

          <div>
            <label
              htmlFor="baseline-rate-input"
              className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5"
            >
              <span>Random Baseline Rate</span>
              <span className="font-mono tabular-nums text-slate-900">
                {(baselineRate * 100).toFixed(0)}%
              </span>
            </label>
            <input
              id="baseline-rate-input"
              type="range"
              min={0.05}
              max={0.25}
              step={0.05}
              value={baselineRate}
              onChange={(e) => setBaselineRate(Number(e.target.value))}
              className="w-full accent-blue-700 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] text-slate-500 font-mono tabular-nums">
              <span>5%</span>
              <span>10% SOP default</span>
              <span>25%</span>
            </div>
          </div>

          <div>
            <label
              htmlFor="seed-input"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              Deterministic PRNG Seed
            </label>
            <input
              id="seed-input"
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
        </div>
      </section>

      {/* Stratum Summary Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-4">
          <div className="text-xs text-slate-500">Audit Manifest Size</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {manifest.summary.selected_clips_count} /{' '}
            {manifest.summary.total_clips}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {(manifest.summary.overall_sample_rate * 100).toFixed(1)}% batch
            coverage
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs text-slate-500">First-10 Calibration Gate</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {manifest.summary.first_10_selected_count} /{' '}
            {manifest.summary.first_10_pool_count}
          </div>
          <div className="text-xs text-emerald-700 font-medium">
            {(manifest.summary.first_10_rate * 100).toFixed(0)}% mandatory
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs text-slate-500">High-Risk Slice Selected</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {manifest.summary.high_risk_selected_count} /{' '}
            {manifest.summary.high_risk_pool_count}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {(manifest.summary.high_risk_actual_rate * 100).toFixed(1)}% post-10
            pool
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs text-slate-500">Random Baseline Selected</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {manifest.summary.baseline_selected_count} /{' '}
            {manifest.summary.baseline_pool_count}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {(manifest.summary.baseline_actual_rate * 100).toFixed(1)}%
            remainder pool
          </div>
        </div>
      </section>

      {/* Audit Manifest Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Generated QA Audit Manifest
          </h3>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            Slices in manifest — hard_cuts:{' '}
            {manifest.summary.risk_slice_counts.hard_cuts ?? 0} ·
            heavy_occlusions:{' '}
            {manifest.summary.risk_slice_counts.heavy_occlusions ?? 0} ·
            rare_classes:{' '}
            {manifest.summary.risk_slice_counts.rare_classes ?? 0}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">#</th>
                <th className="py-2.5 px-4 font-semibold">Clip ID</th>
                <th className="py-2.5 px-4 font-semibold">Selection Stratum</th>
                <th className="py-2.5 px-4 font-semibold">Priority</th>
                <th className="py-2.5 px-4 font-semibold">Risk Slices</th>
                <th className="py-2.5 px-4 font-semibold">QA Checklist Focus</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {manifest.audit_manifest.map((entry) => (
                <tr key={entry.clip_id} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500">
                    {entry.batch_position}
                  </td>
                  <td className="py-2.5 px-4 font-mono font-medium text-slate-900 whitespace-nowrap">
                    {entry.clip_id}
                  </td>
                  <td className="py-2.5 px-4 font-mono text-slate-700 whitespace-nowrap">
                    {entry.selection_reason}
                  </td>
                  <td className="py-2.5 px-4 font-mono whitespace-nowrap">
                    <span
                      className={
                        entry.priority === 'P0_CALIBRATION'
                          ? 'text-blue-700 font-semibold'
                          : entry.priority === 'P1_HIGH_RISK'
                          ? 'text-amber-700 font-semibold'
                          : 'text-slate-600'
                      }
                    >
                      {entry.priority}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 font-mono text-slate-600">
                    {entry.risk_slices.length > 0
                      ? entry.risk_slices.join(', ')
                      : 'baseline_clean'}
                  </td>
                  <td className="py-2.5 px-4 font-mono text-slate-600">
                    {entry.qa_checklist_focus.join(' · ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
