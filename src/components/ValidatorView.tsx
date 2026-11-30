import { useMemo, useState } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, RotateCcw, Code2 } from 'lucide-react';
import {
  DEFAULT_VALIDATION_CONFIG,
  validateBatch,
  validateClip,
  type ClipPayload,
} from '../qaEngine';

interface ValidatorViewProps {
  clips: ClipPayload[];
  onResetAll: () => void;
  onUpdateClip: (clipId: string, updated: ClipPayload) => void;
}

export function ValidatorView({
  clips,
  onResetAll,
  onUpdateClip,
}: ValidatorViewProps) {
  const [filter, setFilter] = useState<'all' | 'failed' | 'passed'>('all');
  const [selectedClipId, setSelectedClipId] = useState<string>(
    clips[1]?.clip_id ?? clips[0]?.clip_id ?? ''
  );
  const [showJsonEditor, setShowJsonEditor] = useState(false);
  const [jsonDraft, setJsonDraft] = useState('');
  const [jsonError, setJsonError] = useState<string | null>(null);

  const batchSummary = useMemo(
    () => validateBatch(clips, DEFAULT_VALIDATION_CONFIG),
    [clips]
  );

  const filteredReports = useMemo(() => {
    return batchSummary.clip_reports.filter((r) => {
      if (filter === 'failed') return !r.passed;
      if (filter === 'passed') return r.passed;
      return true;
    });
  }, [batchSummary.clip_reports, filter]);

  const activeClip =
    clips.find((c) => c.clip_id === selectedClipId) ?? clips[0];
  const activeReport = useMemo(
    () =>
      activeClip
        ? validateClip(activeClip, DEFAULT_VALIDATION_CONFIG)
        : null,
    [activeClip]
  );

  const handleSelectClip = (clipId: string) => {
    setSelectedClipId(clipId);
    const found = clips.find((c) => c.clip_id === clipId);
    if (found) {
      setJsonDraft(JSON.stringify(found, null, 2));
      setJsonError(null);
    }
  };

  const handleToggleEditor = () => {
    if (!showJsonEditor && activeClip) {
      setJsonDraft(JSON.stringify(activeClip, null, 2));
      setJsonError(null);
    }
    setShowJsonEditor((prev) => !prev);
  };

  const handleApplyJson = () => {
    try {
      const parsed = JSON.parse(jsonDraft) as ClipPayload;
      if (!parsed || typeof parsed !== 'object' || !parsed.clip_id) {
        setJsonError("Payload must be a JSON object containing 'clip_id'.");
        return;
      }
      setJsonError(null);
      onUpdateClip(activeClip.clip_id, parsed);
      setSelectedClipId(parsed.clip_id);
    } catch (err) {
      setJsonError(
        err instanceof Error ? err.message : 'Invalid JSON syntax.'
      );
    }
  };

  const totalDuration = activeClip?.duration_frames ?? 600;

  return (
    <div className="space-y-6">
      {/* Batch Acceptance Gates Strip */}
      <section
        aria-label="Batch acceptance gates"
        className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200"
      >
        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">
            Class Accuracy (Gate &ge; 98.0%)
          </div>
          <div className="mt-1 flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono tabular-nums">
              {batchSummary.aggregate_class_accuracy !== null
                ? `${(batchSummary.aggregate_class_accuracy * 100).toFixed(1)}%`
                : 'N/A'}
            </span>
            <span
              className={`text-xs font-medium ${
                batchSummary.gates.class_accuracy_gate
                  ? 'text-emerald-700'
                  : 'text-red-700'
              }`}
            >
              {batchSummary.gates.class_accuracy_gate ? 'Pass' : 'Below Gate'}
            </span>
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">
            Boundary Compliance (Gate &ge; 95.0%)
          </div>
          <div className="mt-1 flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono tabular-nums">
              {batchSummary.aggregate_boundary_compliance_rate !== null
                ? `${(
                    batchSummary.aggregate_boundary_compliance_rate * 100
                  ).toFixed(1)}%`
                : 'N/A'}
            </span>
            <span
              className={`text-xs font-medium ${
                batchSummary.gates.boundary_compliance_gate
                  ? 'text-emerald-700'
                  : 'text-red-700'
              }`}
            >
              {batchSummary.gates.boundary_compliance_gate
                ? 'Pass'
                : 'Below Gate'}
            </span>
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">
            Structural Violations (Gate = 0)
          </div>
          <div className="mt-1 flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono tabular-nums">
              {batchSummary.total_violations}
            </span>
            <span
              className={`text-xs font-medium ${
                batchSummary.gates.zero_structural_violations
                  ? 'text-emerald-700'
                  : 'text-red-700'
              }`}
            >
              {batchSummary.critical_violation_count} critical
            </span>
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">
            Mean Spatial IoU (Gold Standard)
          </div>
          <div className="mt-1 flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono tabular-nums">
              {batchSummary.aggregate_mean_spatial_iou !== null
                ? batchSummary.aggregate_mean_spatial_iou.toFixed(3)
                : 'N/A'}
            </span>
            <span className="text-xs text-slate-500 tabular-nums">
              {batchSummary.passed_clips}/{batchSummary.total_clips} clips pass
            </span>
          </div>
        </div>
      </section>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Rail: Clip Queue */}
        <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="p-4 border-b border-slate-200 flex items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Clip Batch ({clips.length})
            </h2>
            <div
              className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md"
              role="group"
              aria-label="Filter clips by validation outcome"
            >
              {(['all', 'failed', 'passed'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setFilter(mode)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    filter === mode
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {mode === 'all'
                    ? 'All'
                    : mode === 'failed'
                    ? `Failed (${batchSummary.failed_clips})`
                    : `Passed (${batchSummary.passed_clips})`}
                </button>
              ))}
            </div>
          </div>

          <div className="divide-y divide-slate-200 max-h-[600px] overflow-y-auto">
            {filteredReports.map((report) => {
              const isSelected = report.clip_id === activeClip?.clip_id;
              return (
                <button
                  key={report.clip_id}
                  type="button"
                  onClick={() => handleSelectClip(report.clip_id)}
                  className={`w-full text-left px-4 py-3 transition-colors cursor-pointer flex items-center justify-between gap-3 ${
                    isSelected
                      ? 'bg-blue-50/70'
                      : 'hover:bg-slate-50 bg-white'
                  }`}
                >
                  <div className="min-w-0">
                    <div
                      className={`text-sm font-medium truncate font-mono ${
                        isSelected ? 'text-blue-800' : 'text-slate-900'
                      }`}
                    >
                      {report.clip_id}
                    </div>
                    <div className="mt-0.5 text-xs text-slate-500 tabular-nums">
                      {report.fps} fps · {report.segment_count} segments ·{' '}
                      {report.violations.length} issues
                    </div>
                  </div>
                  <div className="shrink-0 flex items-center gap-1.5 text-xs font-medium">
                    {report.passed ? (
                      <>
                        <CheckCircle2
                          className="w-4 h-4 text-emerald-600"
                          aria-hidden="true"
                        />
                        <span className="text-emerald-700">Pass</span>
                      </>
                    ) : (
                      <>
                        <XCircle
                          className="w-4 h-4 text-red-600"
                          aria-hidden="true"
                        />
                        <span className="text-red-700">Fail</span>
                      </>
                    )}
                  </div>
                </button>
              );
            })}
            {filteredReports.length === 0 && (
              <div className="p-6 text-center text-sm text-slate-500">
                No clips match the selected filter.
              </div>
            )}
          </div>
        </aside>

        {/* Right Detail: Timeline Scrubbing & Violations */}
        {activeClip && activeReport && (
          <div className="lg:col-span-8 space-y-6">
            <div className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
                <div>
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-lg font-semibold text-slate-900 font-mono">
                      {activeClip.clip_id}
                    </h2>
                    <span
                      className={`text-xs font-semibold ${
                        activeReport.passed
                          ? 'text-emerald-700'
                          : 'text-red-700'
                      }`}
                    >
                      {activeReport.passed ? 'Gate Pass' : 'Gate Fail'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500 tabular-nums">
                    {activeClip.fps} fps · {totalDuration} frames · Rubric{' '}
                    {activeClip.rubric_version} · Hard cuts:{' '}
                    {activeClip.hard_cuts.length > 0
                      ? activeClip.hard_cuts.join(', ')
                      : 'None'}
                  </p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleToggleEditor}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                    {showJsonEditor ? 'Hide JSON' : 'Edit Clip JSON'}
                  </button>
                  <button
                    type="button"
                    onClick={onResetAll}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    Reset Sample
                  </button>
                </div>
              </div>

              {/* Clip Metrics Row */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-4 border-b border-slate-200">
                <div>
                  <div className="text-xs text-slate-500">Class Accuracy</div>
                  <div className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                    {activeReport.class_accuracy !== null
                      ? `${(activeReport.class_accuracy * 100).toFixed(1)}%`
                      : 'No GT'}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">
                    Boundary Compliance
                  </div>
                  <div className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                    {activeReport.boundary_compliance_rate !== null
                      ? `${(
                          activeReport.boundary_compliance_rate * 100
                        ).toFixed(1)}%`
                      : 'No GT'}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Mean Spatial IoU</div>
                  <div className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                    {activeReport.mean_spatial_iou !== null
                      ? activeReport.mean_spatial_iou.toFixed(3)
                      : 'N/A'}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">
                    Mean Temporal IoU
                  </div>
                  <div className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                    {activeReport.mean_temporal_iou !== null
                      ? activeReport.mean_temporal_iou.toFixed(3)
                      : 'N/A'}
                  </div>
                </div>
              </div>

              {/* Frame-Accurate Timeline */}
              <div className="pt-4">
                <div className="flex items-center justify-between text-xs text-slate-600 mb-2">
                  <span className="font-medium text-slate-800">
                    Temporal Timeline (Frames 0 to {totalDuration})
                  </span>
                  <span className="font-mono tabular-nums">
                    Dashed Red = Hard Camera Cuts
                  </span>
                </div>

                <div
                  className="relative bg-slate-50 border border-slate-200 rounded-md px-3 pb-3 pt-8 space-y-2.5 overflow-hidden"
                  data-testid="temporal-timeline"
                >
                  {/* Hard Cut Vertical Markers */}
                  {activeClip.hard_cuts.map((cutFrame) => {
                    const leftPct = Math.min(
                      100,
                      Math.max(0, (cutFrame / totalDuration) * 100)
                    );
                    return (
                      <div
                        key={cutFrame}
                        style={{ left: `${leftPct}%` }}
                        className="absolute top-0 bottom-0 border-l-2 border-dashed border-red-500 z-10 pointer-events-none"
                      >
                        <span className="absolute top-1.5 left-1 text-[10px] font-mono font-semibold text-red-700 bg-white/95 border border-red-200 px-1.5 py-0.5 rounded whitespace-nowrap">
                          cut @{cutFrame}
                        </span>
                      </div>
                    );
                  })}

                  {/* Predicted Track */}
                  <div>
                    <div className="text-[11px] font-medium text-slate-500 mb-1">
                      Predicted Segments
                    </div>
                    <div className="relative h-7 bg-slate-200/70 rounded">
                      {activeClip.segments.map((seg) => {
                        const left = (seg.start_frame / totalDuration) * 100;
                        const width = Math.max(
                          1.5,
                          ((seg.end_frame - seg.start_frame) / totalDuration) *
                            100
                        );
                        const hasErr = activeReport.violations.some(
                          (v) => v.segment_id === seg.segment_id
                        );
                        return (
                          <div
                            key={seg.segment_id}
                            title={`${seg.label} [${seg.start_frame}, ${seg.end_frame})`}
                            style={{ left: `${left}%`, width: `${width}%` }}
                            className={`absolute top-1 bottom-1 rounded px-1.5 flex items-center text-[11px] font-mono truncate border ${
                              hasErr
                                ? 'bg-red-100 border-red-400 text-red-900'
                                : 'bg-blue-100 border-blue-400 text-blue-900'
                            }`}
                          >
                            {seg.label}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Ground Truth Track */}
                  {activeClip.ground_truth && (
                    <div>
                      <div className="text-[11px] font-medium text-slate-500 mb-1">
                        Gold-Standard Ground Truth
                      </div>
                      <div className="relative h-7 bg-slate-200/70 rounded">
                        {activeClip.ground_truth.map((gt) => {
                          const left = (gt.start_frame / totalDuration) * 100;
                          const width = Math.max(
                            1.5,
                            ((gt.end_frame - gt.start_frame) / totalDuration) *
                              100
                          );
                          return (
                            <div
                              key={gt.segment_id}
                              title={`GT: ${gt.label} [${gt.start_frame}, ${gt.end_frame})`}
                              style={{ left: `${left}%`, width: `${width}%` }}
                              className="absolute top-1 bottom-1 rounded px-1.5 flex items-center text-[11px] font-mono truncate bg-emerald-100 border border-emerald-400 text-emerald-900"
                            >
                              {gt.label}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Logged Occlusions Track */}
                  {(activeClip.occlusion_events?.length ?? 0) > 0 && (
                    <div>
                      <div className="text-[11px] font-medium text-slate-500 mb-1">
                        Logged Occlusion Events
                      </div>
                      <div className="relative h-5 bg-slate-200/70 rounded">
                        {activeClip.occlusion_events?.map((ev, i) => {
                          const left = (ev.start_frame / totalDuration) * 100;
                          const width = Math.max(
                            1.5,
                            ((ev.end_frame - ev.start_frame) / totalDuration) *
                              100
                          );
                          return (
                            <div
                              key={i}
                              title={`${ev.reason ?? 'occlusion'} [${ev.start_frame}, ${ev.end_frame})`}
                              style={{ left: `${left}%`, width: `${width}%` }}
                              className="absolute top-0.5 bottom-0.5 rounded bg-amber-200 border border-amber-500 text-[10px] font-mono px-1 text-amber-900 truncate"
                            >
                              {ev.reason ?? 'occluded'}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Optional Live JSON Editor */}
              {showJsonEditor && (
                <div className="mt-4 pt-4 border-t border-slate-200">
                  <div className="flex items-center justify-between mb-2">
                    <label
                      htmlFor="clip-json-editor"
                      className="text-xs font-semibold text-slate-800"
                    >
                      Live Clip JSON Editor (Modify frames or cuts and apply)
                    </label>
                    <button
                      type="button"
                      onClick={handleApplyJson}
                      className="px-3 py-1.5 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md cursor-pointer whitespace-nowrap shrink-0"
                    >
                      Apply &amp; Re-Validate
                    </button>
                  </div>
                  <textarea
                    id="clip-json-editor"
                    value={jsonDraft}
                    onChange={(e) => setJsonDraft(e.target.value)}
                    rows={12}
                    spellCheck={false}
                    className="w-full font-mono text-xs bg-slate-950 text-slate-100 p-3 rounded-md border border-slate-300 focus:outline-none focus:ring-2 focus:ring-blue-600"
                  />
                  {jsonError && (
                    <p className="mt-1.5 text-xs text-red-700 font-medium">
                      {jsonError}
                    </p>
                  )}
                </div>
              )}
            </div>

            {/* Violations Table */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  QA Validation Findings ({activeReport.violations.length})
                </h3>
                <span className="text-xs text-slate-500">
                  Tolerance: &plusmn;{DEFAULT_VALIDATION_CONFIG.boundary_tolerance_frames} frames
                </span>
              </div>
              {activeReport.violations.length === 0 ? (
                <div className="p-5 flex items-center gap-2.5 text-sm text-emerald-800 bg-emerald-50/40">
                  <CheckCircle2
                    className="w-4 h-4 text-emerald-600 shrink-0"
                    aria-hidden="true"
                  />
                  <span>
                    Zero structural or rubric violations detected. All temporal
                    and spatial gates satisfied.
                  </span>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="py-2.5 px-4 font-semibold">Code</th>
                        <th className="py-2.5 px-4 font-semibold">Severity</th>
                        <th className="py-2.5 px-4 font-semibold">Segment</th>
                        <th className="py-2.5 px-4 font-semibold">Diagnostic</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {activeReport.violations.map((v, idx) => (
                        <tr key={idx} className="hover:bg-slate-50/70">
                          <td className="py-2.5 px-4 font-mono font-medium text-slate-900 whitespace-nowrap">
                            {v.code}
                          </td>
                          <td className="py-2.5 px-4 whitespace-nowrap">
                            <span
                              className={`inline-flex items-center gap-1 font-medium ${
                                v.severity === 'critical'
                                  ? 'text-red-700'
                                  : 'text-amber-700'
                              }`}
                            >
                              <AlertTriangle
                                className="w-3.5 h-3.5"
                                aria-hidden="true"
                              />
                              {v.severity}
                            </span>
                          </td>
                          <td className="py-2.5 px-4 font-mono text-slate-600 whitespace-nowrap">
                            {v.segment_id ?? 'clip-level'}
                          </td>
                          <td className="py-2.5 px-4 text-slate-700">
                            {v.message}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Segment Match Table against Gold Truth */}
            {activeReport.segment_matches.length > 0 && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Ground-Truth Alignment &amp; Spatial IoU
                  </h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="py-2.5 px-4 font-semibold">GT Segment</th>
                        <th className="py-2.5 px-4 font-semibold">Pred Segment</th>
                        <th className="py-2.5 px-4 font-semibold">Label Match</th>
                        <th className="py-2.5 px-4 font-semibold text-right">
                          &Delta; Start / &Delta; End
                        </th>
                        <th className="py-2.5 px-4 font-semibold text-right">
                          Temporal IoU
                        </th>
                        <th className="py-2.5 px-4 font-semibold text-right">
                          Spatial IoU
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {activeReport.segment_matches.map((m) => (
                        <tr key={m.gt_segment_id} className="hover:bg-slate-50/70">
                          <td className="py-2.5 px-4 font-mono text-slate-900">
                            {m.gt_segment_id} ({m.gt_label})
                          </td>
                          <td className="py-2.5 px-4 font-mono text-slate-700">
                            {m.pred_segment_id
                              ? `${m.pred_segment_id} (${m.pred_label})`
                              : 'Unmatched'}
                          </td>
                          <td className="py-2.5 px-4 font-medium">
                            <span
                              className={
                                m.class_match
                                  ? 'text-emerald-700'
                                  : 'text-red-700'
                              }
                            >
                              {m.class_match ? 'Match' : 'Mismatch'}
                            </span>
                          </td>
                          <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                            <span
                              className={
                                m.boundary_compliant
                                  ? 'text-emerald-700'
                                  : 'text-red-700 font-semibold'
                              }
                            >
                              {m.start_offset_frames !== null
                                ? `${m.start_offset_frames >= 0 ? '+' : ''}${
                                    m.start_offset_frames
                                  }f / ${
                                    (m.end_offset_frames ?? 0) >= 0 ? '+' : ''
                                  }${m.end_offset_frames}f`
                                : 'Missed'}
                            </span>
                          </td>
                          <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                            {m.temporal_iou.toFixed(3)}
                          </td>
                          <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                            {m.spatial_iou !== null
                              ? m.spatial_iou.toFixed(3)
                              : 'N/A'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
