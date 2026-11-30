import { useMemo, useState } from 'react';
import { evaluateReworkDecision } from '../qaEngine';

const SCRUBBING_STEPS = [
  {
    step: '01. Macro Pass (1.5x–2.0x Playback)',
    purpose: 'Establish scene topology, hard cuts, actor tracks, and gross label sanity.',
    actions: [
      'Verify every hard camera cut (dissolve < 3 frames or angle switch) is logged in hard_cuts.',
      'Confirm no labeled event segment bar crosses any cut boundary.',
      'Inventory all effector tracks and flag unlogged occlusions or missing/duplicate spans.',
    ],
  },
  {
    step: '02. Single-Frame Isolation (Frame-by-Frame Stepping)',
    purpose: 'Lock half-open [start_frame, end_frame) intervals to exact kinematic contact.',
    actions: [
      'Pinpoint onset start_frame on the first frame of tool/object engagement (exclude empty reach).',
      'Pinpoint offset end_frame on the first neutral frame after release or completion.',
      'Split ongoing actions cleanly at cut frame c: Shot A ends at c, Shot B starts at c.',
    ],
  },
  {
    step: '03. 1-Second Pre/Post Buffer Check (±fps Frames)',
    purpose: 'Eliminate anticipatory motion bleed, hesitant starts, and premature cutoffs.',
    actions: [
      'Scrub [start_frame - fps, start_frame) at 0.5x to verify no true onset occurred earlier.',
      'Scrub [end_frame, end_frame + fps) to confirm completion tail was not prematurely clipped.',
      'Verify any same-track, same-label gap <= 15 frames is backed by an occlusion_events log.',
    ],
  },
];

const EDGE_CASE_EXAMPLES = [
  {
    id: 'EC-2026-001',
    rubric: '2.4.0',
    trigger: 'Continuous manipulation remains active across a hard camera cut at frame c.',
    slices: 'All action classes · hard_cuts slice',
    positive:
      'Split at cut frame c: terminate Shot A at [110, 150) and open Shot B at [150, 195) with re-anchored bbox.',
    negative:
      'Do not emit one continuous interval [110, 195) across frame 150; breaks optical flow and fails CUT_BRIDGING_ERROR.',
    check: 'TemporalQAValidator enforces !(start_frame < c < end_frame) with 0 violations permitted.',
  },
  {
    id: 'EC-2026-002',
    rubric: '2.4.0',
    trigger: 'Foreground object blocks >= 30% of effector for 4–15 frames mid-action without a cut.',
    slices: 'scan_parcel, lift_crate, syringe_draw · heavy_occlusions slice',
    positive:
      'Close pre-occlusion span at [50, 140), log occlusion_events [140, 152), and reopen [152, 250) on clear re-emergence.',
    negative:
      'Do not leave an unexplained 4–15 frame gap without occlusion_events or hallucinate hidden coordinates.',
    check: 'TemporalQAValidator checks every same-track gap <= 15 frames against occlusion_events.',
  },
  {
    id: 'EC-2026-003',
    rubric: '2.4.0',
    trigger: 'Actor reaches toward vessel for 6–18 frames before pipette tip immersion or plunger press.',
    slices: 'pipette_dispense, syringe_draw, emergency_stop · rare_classes slice',
    positive:
      'Anchor start_frame on physical contact/immersion verified via the 1-second pre-onset buffer check (>= 6 frames).',
    negative:
      'Do not include idle air transport frames or emit sub-6-frame micro-fragments (DURATION_BELOW_MIN).',
    check: 'Boundary offset within ±2 frames (>= 95% compliance gate) and duration >= 6 frames.',
  },
];

export function PlaybookView() {
  const [spotAuditSize, setSpotAuditSize] = useState(25);
  const [affectedClips, setAffectedClips] = useState(3);
  const [projectedCA, setProjectedCA] = useState(97.2);
  const [projectedBC, setProjectedBC] = useState(92.5);
  const [localized, setLocalized] = useState(true);

  const decision = useMemo(
    () =>
      evaluateReworkDecision({
        spotAuditSize,
        affectedClipsCount: affectedClips,
        projectedClassAccuracy: projectedCA,
        projectedBoundaryCompliance: projectedBC,
        localizedToSliceOrAnnotator: localized,
      }),
    [spotAuditSize, affectedClips, projectedCA, projectedBC, localized]
  );

  return (
    <div className="space-y-8">
      {/* Three-Step Scrubbing Workflow */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="pb-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            Three-Step Scrubbing Workflow (SOP-QA-TEMP-2.4)
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Mandatory inspection sequence for every clip selected in the QA
            audit manifest.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-slate-200 pt-5 gap-6 md:gap-0">
          {SCRUBBING_STEPS.map((item) => (
            <div key={item.step} className="md:px-5 first:md:pl-0 last:md:pr-0">
              <h3 className="text-sm font-semibold text-slate-900">
                {item.step}
              </h3>
              <p className="mt-1 text-xs text-slate-500">{item.purpose}</p>
              <ul className="mt-3 space-y-2 text-xs text-slate-700 list-disc pl-4">
                {item.actions.map((act, i) => (
                  <li key={i}>{act}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* Seven-Field Edge-Case Schema */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-6 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            Seven-Field Edge-Case Documentation Schema
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Fields: edge_case_id · rubric_version · trigger_condition ·
            affected_classes_and_slices · positive_rule (&ldquo;Do This&rdquo;)
            · negative_rule (&ldquo;Do Not Do This&rdquo;) ·
            audit_verification_check
          </p>
        </div>

        <div className="divide-y divide-slate-200">
          {EDGE_CASE_EXAMPLES.map((ec) => (
            <div key={ec.id} className="p-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-sm font-semibold text-slate-900 font-mono">
                  {ec.id} · Rubric {ec.rubric}
                </div>
                <div className="text-xs text-slate-500">{ec.slices}</div>
              </div>
              <p className="text-xs text-slate-700">
                <span className="font-semibold text-slate-900">
                  Trigger Condition:{' '}
                </span>
                {ec.trigger}
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                <div className="p-3.5 rounded-md bg-emerald-50/50 border border-emerald-200">
                  <div className="text-xs font-semibold text-emerald-800">
                    Positive Rule (Do This)
                  </div>
                  <p className="mt-1 text-xs text-slate-800">{ec.positive}</p>
                </div>
                <div className="p-3.5 rounded-md bg-red-50/50 border border-red-200">
                  <div className="text-xs font-semibold text-red-800">
                    Negative Rule (Do Not Do This)
                  </div>
                  <p className="mt-1 text-xs text-slate-800">{ec.negative}</p>
                </div>
              </div>
              <div className="text-xs text-slate-600 font-mono">
                Audit Check: {ec.check}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Mid-Project Rework Decision Matrix + Interactive Calculator */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-6">
        <div className="pb-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">
            Mid-Project Rework Decision Matrix (Stratified 20–30 Clip Spot Audit)
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Evaluate rubric changes or drift on 20–30 stratified clips before
            issuing backfill or full rework orders.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Interactive Spot Audit Inputs */}
          <div className="lg:col-span-5 space-y-4">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label
                  htmlFor="spot-audit-size"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Spot Audit Size (20–30)
                </label>
                <input
                  id="spot-audit-size"
                  type="number"
                  min={20}
                  max={30}
                  value={spotAuditSize}
                  onChange={(e) =>
                    setSpotAuditSize(
                      Math.min(30, Math.max(20, Number(e.target.value) || 20))
                    )
                  }
                  className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md"
                />
              </div>
              <div>
                <label
                  htmlFor="affected-clips"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Affected Clips
                </label>
                <input
                  id="affected-clips"
                  type="number"
                  min={0}
                  max={spotAuditSize}
                  value={affectedClips}
                  onChange={(e) =>
                    setAffectedClips(
                      Math.min(
                        spotAuditSize,
                        Math.max(0, Number(e.target.value) || 0)
                      )
                    )
                  }
                  className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label
                  htmlFor="proj-ca"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Projected Class Acc (%)
                </label>
                <input
                  id="proj-ca"
                  type="number"
                  step={0.1}
                  min={50}
                  max={100}
                  value={projectedCA}
                  onChange={(e) => setProjectedCA(Number(e.target.value) || 0)}
                  className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md"
                />
              </div>
              <div>
                <label
                  htmlFor="proj-bc"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Projected Boundary (%)
                </label>
                <input
                  id="proj-bc"
                  type="number"
                  step={0.1}
                  min={50}
                  max={100}
                  value={projectedBC}
                  onChange={(e) => setProjectedBC(Number(e.target.value) || 0)}
                  className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md"
                />
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={localized}
                onChange={(e) => setLocalized(e.target.checked)}
                className="rounded border-slate-300 accent-blue-700"
              />
              <span>
                Error topology is localized (&le; 2 classes, specific cut slice,
                or 1–2 annotators)
              </span>
            </label>
          </div>

          {/* Decision Output */}
          <div className="lg:col-span-7 p-5 rounded-lg border border-slate-200 bg-slate-50 space-y-3">
            <div className="flex items-baseline justify-between gap-4">
              <div>
                <div className="text-xs text-slate-500">
                  Recommended Governance Action
                </div>
                <div
                  data-testid="rework-recommendation"
                  className={`mt-1 text-xl font-semibold ${
                    decision.recommendation === 'Leave As-Is'
                      ? 'text-emerald-700'
                      : decision.recommendation === 'Selective Backfill'
                      ? 'text-amber-700'
                      : 'text-red-700'
                  }`}
                >
                  {decision.recommendation}
                </div>
              </div>
              <div className="text-right">
                <div className="text-xs text-slate-500">Affected Clip Rate</div>
                <div className="mt-1 text-lg font-mono font-semibold tabular-nums text-slate-900">
                  {decision.affectedClipRate.toFixed(1)}%
                </div>
              </div>
            </div>
            <p className="text-xs text-slate-700">{decision.rationale}</p>
            <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
              {decision.nextSteps.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ul>
          </div>
        </div>

        {/* Full Reference Matrix */}
        <div className="overflow-x-auto border border-slate-200 rounded-md">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Dimension</th>
                <th
                  className={`py-2.5 px-4 font-semibold ${
                    decision.recommendation === 'Leave As-Is'
                      ? 'bg-emerald-50 text-emerald-900'
                      : ''
                  }`}
                >
                  Leave As-Is
                </th>
                <th
                  className={`py-2.5 px-4 font-semibold ${
                    decision.recommendation === 'Selective Backfill'
                      ? 'bg-amber-50 text-amber-900'
                      : ''
                  }`}
                >
                  Selective Backfill
                </th>
                <th
                  className={`py-2.5 px-4 font-semibold ${
                    decision.recommendation === 'Full Rework'
                      ? 'bg-red-50 text-red-900'
                      : ''
                  }`}
                >
                  Full Rework
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              <tr>
                <td className="py-2.5 px-4 font-medium text-slate-900">
                  Spot-Audit Prevalence
                </td>
                <td className="py-2.5 px-4 font-mono">&lt; 5% (0–1 / 25)</td>
                <td className="py-2.5 px-4 font-mono">5%–20% (2–5 / 25)</td>
                <td className="py-2.5 px-4 font-mono">&gt; 20% (&ge; 6 / 25)</td>
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-slate-900">
                  Acceptance Gate Status
                </td>
                <td className="py-2.5 px-4">CA &ge; 98% and BC &ge; 95%</td>
                <td className="py-2.5 px-4">CA 95–97.9% or BC 88–94.9%</td>
                <td className="py-2.5 px-4">CA &lt; 95% or BC &lt; 88%</td>
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-slate-900">
                  Error Topology
                </td>
                <td className="py-2.5 px-4">Isolated random noise</td>
                <td className="py-2.5 px-4">
                  Localized to &le; 2 classes / slice
                </td>
                <td className="py-2.5 px-4">Systemic cross-batch drift</td>
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-slate-900">
                  Operational Action
                </td>
                <td className="py-2.5 px-4">Log 7-field edge case; go-forward</td>
                <td className="py-2.5 px-4">
                  Freeze affected slice &amp; patch queue
                </td>
                <td className="py-2.5 px-4">
                  Quarantine batch, bump rubric &amp; re-label
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
