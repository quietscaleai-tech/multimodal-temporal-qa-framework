export interface Segment {
  segment_id: string;
  label: string;
  track_id?: string;
  start_frame: number;
  end_frame: number;
  start_time?: number | null;
  end_time?: number | null;
  bbox?: [number, number, number, number];
  occluded?: boolean;
  occlusion_ratio?: number;
}

export interface OcclusionEvent {
  start_frame: number;
  end_frame: number;
  reason?: string;
}

export interface ClipMetadata {
  domain?: string;
  occlusion_ratio?: number;
  has_heavy_occlusion?: boolean;
  annotator_id?: string;
  batch_index?: number;
}

export interface ClipPayload {
  clip_id: string;
  fps: number;
  duration_frames?: number;
  hard_cuts: number[];
  rubric_version: string;
  metadata?: ClipMetadata;
  occlusion_events?: OcclusionEvent[];
  segments: Segment[];
  ground_truth?: Segment[] | null;
}

export interface ValidationConfig {
  min_duration_frames: number;
  max_duration_frames: number;
  boundary_tolerance_frames: number;
  frame_alignment_epsilon_frames: number;
  min_spatial_iou_match: number;
  min_temporal_iou_match: number;
  occlusion_gap_max_frames: number;
  class_accuracy_gate: number;
  boundary_compliance_gate: number;
  expected_rubric_version?: string | null;
  duplicate_temporal_iou_threshold: number;
}

export const DEFAULT_VALIDATION_CONFIG: ValidationConfig = {
  min_duration_frames: 6,
  max_duration_frames: 900,
  boundary_tolerance_frames: 2,
  frame_alignment_epsilon_frames: 0.05,
  min_spatial_iou_match: 0.5,
  min_temporal_iou_match: 0.3,
  occlusion_gap_max_frames: 15,
  class_accuracy_gate: 0.98,
  boundary_compliance_gate: 0.95,
  expected_rubric_version: '2.4.0',
  duplicate_temporal_iou_threshold: 0.9,
};

export interface ValidationViolation {
  code: string;
  severity: 'critical' | 'error' | 'warning';
  clip_id: string;
  segment_id: string | null;
  message: string;
  details: Record<string, unknown>;
}

export interface SegmentMatchResult {
  gt_segment_id: string;
  pred_segment_id: string | null;
  gt_label: string;
  pred_label: string | null;
  class_match: boolean;
  start_offset_frames: number | null;
  end_offset_frames: number | null;
  boundary_compliant: boolean;
  temporal_iou: number;
  spatial_iou: number | null;
}

export interface ClipValidationReport {
  clip_id: string;
  fps: number;
  rubric_version: string;
  segment_count: number;
  ground_truth_count: number;
  violations: ValidationViolation[];
  segment_matches: SegmentMatchResult[];
  class_accuracy: number | null;
  boundary_compliance_rate: number | null;
  mean_temporal_iou: number | null;
  mean_spatial_iou: number | null;
  gates: {
    structural_integrity: boolean;
    class_accuracy_gate: boolean;
    boundary_compliance_gate: boolean;
  };
  passed: boolean;
}

export interface BatchValidationSummary {
  total_clips: number;
  passed_clips: number;
  failed_clips: number;
  total_violations: number;
  critical_violation_count: number;
  violation_counts_by_code: Record<string, number>;
  evaluated_gt_clips: number;
  aggregate_class_accuracy: number | null;
  aggregate_boundary_compliance_rate: number | null;
  aggregate_mean_spatial_iou: number | null;
  aggregate_mean_temporal_iou: number | null;
  gates: {
    zero_structural_violations: boolean;
    class_accuracy_gate: boolean;
    boundary_compliance_gate: boolean;
  };
  batch_passed: boolean;
  clip_reports: ClipValidationReport[];
}

export function computeSpatialIoU(
  bboxA?: readonly number[] | null,
  bboxB?: readonly number[] | null
): number | null {
  if (!bboxA || !bboxB) return null;
  if (bboxA.length !== 4 || bboxB.length !== 4) {
    throw new Error('Bounding boxes must contain 4 coordinates [x1, y1, x2, y2].');
  }
  const [ax1, ay1, ax2, ay2] = bboxA;
  const [bx1, by1, bx2, by2] = bboxB;
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  if (areaA <= 0 || areaB <= 0) return 0;
  const interX1 = Math.max(ax1, bx1);
  const interY1 = Math.max(ay1, by1);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);
  const interArea = Math.max(0, interX2 - interX1) * Math.max(0, interY2 - interY1);
  const unionArea = areaA + areaB - interArea;
  if (unionArea <= 0) return 0;
  return Number((interArea / unionArea).toFixed(6));
}

export function computeTemporalIoU(
  startA: number,
  endA: number,
  startB: number,
  endB: number
): number {
  const lenA = Math.max(0, endA - startA);
  const lenB = Math.max(0, endB - startB);
  if (lenA === 0 || lenB === 0) return 0;
  const inter = Math.max(0, Math.min(endA, endB) - Math.max(startA, startB));
  const union = lenA + lenB - inter;
  if (union <= 0) return 0;
  return Number((inter / union).toFixed(6));
}

function isExactInt(val: unknown): val is number {
  return typeof val === 'number' && Number.isInteger(val) && Number.isFinite(val);
}

function intervalCoveredByOcclusions(
  gapStart: number,
  gapEnd: number,
  occlusionEvents: readonly OcclusionEvent[]
): boolean {
  if (gapEnd <= gapStart) return true;
  const gapLen = gapEnd - gapStart;
  const intervals: Array<[number, number]> = [];
  for (const ev of occlusionEvents) {
    if (isExactInt(ev.start_frame) && isExactInt(ev.end_frame) && ev.end_frame > ev.start_frame) {
      const s = Math.max(gapStart, ev.start_frame);
      const e = Math.min(gapEnd, ev.end_frame);
      if (e > s) intervals.push([s, e]);
    }
  }
  if (intervals.length === 0) return false;
  intervals.sort((a, b) => a[0] - b[0]);
  let covered = 0;
  let [mStart, mEnd] = intervals[0];
  for (let i = 1; i < intervals.length; i++) {
    const [s, e] = intervals[i];
    if (s <= mEnd) {
      mEnd = Math.max(mEnd, e);
    } else {
      covered += mEnd - mStart;
      mStart = s;
      mEnd = e;
    }
  }
  covered += mEnd - mStart;
  return covered >= gapLen;
}

export function validateClip(
  clip: ClipPayload,
  config: ValidationConfig = DEFAULT_VALIDATION_CONFIG
): ClipValidationReport {
  const clipId = clip.clip_id || '<unknown>';
  const fps = typeof clip.fps === 'number' && Number.isFinite(clip.fps) ? clip.fps : 0;
  const durationFrames = clip.duration_frames;
  const rubricVersion = (clip.rubric_version ?? '').trim();
  const hardCuts = [...(clip.hard_cuts ?? [])]
    .filter(isExactInt)
    .sort((a, b) => a - b);
  const segments = clip.segments ?? [];
  const occlusionEvents = clip.occlusion_events ?? [];
  const groundTruth = clip.ground_truth ?? null;

  const violations: ValidationViolation[] = [];

  if (fps <= 0) {
    violations.push({
      code: 'INVALID_FPS',
      severity: 'critical',
      clip_id: clipId,
      segment_id: null,
      message: `Clip fps must be > 0, got ${clip.fps}.`,
      details: {},
    });
  }

  if (!rubricVersion) {
    violations.push({
      code: 'MISSING_RUBRIC_VERSION',
      severity: 'critical',
      clip_id: clipId,
      segment_id: null,
      message: "Clip is missing required 'rubric_version'.",
      details: {},
    });
  } else if (
    config.expected_rubric_version &&
    rubricVersion !== config.expected_rubric_version
  ) {
    violations.push({
      code: 'RUBRIC_VERSION_MISMATCH',
      severity: 'error',
      clip_id: clipId,
      segment_id: null,
      message: `Expected rubric_version '${config.expected_rubric_version}', found '${rubricVersion}'.`,
      details: { expected: config.expected_rubric_version, actual: rubricVersion },
    });
  }

  const validSegments: Segment[] = [];
  segments.forEach((seg, idx) => {
    const segId = seg.segment_id || `seg_${idx}`;
    const startF = seg.start_frame;
    const endF = seg.end_frame;

    if (!isExactInt(startF) || !isExactInt(endF)) {
      violations.push({
        code: 'FRAME_ALIGNMENT_ERROR',
        severity: 'critical',
        clip_id: clipId,
        segment_id: segId,
        message: `Segment '${segId}' must use integer frame boundaries.`,
        details: { start_frame: startF, end_frame: endF },
      });
      return;
    }

    if (
      startF < 0 ||
      endF <= startF ||
      (isExactInt(durationFrames) && endF > durationFrames)
    ) {
      violations.push({
        code: 'INVALID_FRAME_RANGE',
        severity: 'critical',
        clip_id: clipId,
        segment_id: segId,
        message: `Segment '${segId}' has out-of-bounds or inverted range [${startF}, ${endF}).`,
        details: { start_frame: startF, end_frame: endF, duration_frames: durationFrames },
      });
      return;
    }

    validSegments.push({ ...seg, segment_id: segId });

    if (fps > 0) {
      const checks: Array<['start_time' | 'end_time', number]> = [
        ['start_time', startF],
        ['end_time', endF],
      ];
      for (const [key, frameVal] of checks) {
        const tsVal = seg[key];
        if (tsVal !== undefined && tsVal !== null) {
          const delta = Math.abs(tsVal * fps - frameVal);
          if (delta > config.frame_alignment_epsilon_frames) {
            violations.push({
              code: 'FRAME_ALIGNMENT_ERROR',
              severity: 'error',
              clip_id: clipId,
              segment_id: segId,
              message: `Segment '${segId}' ${key}=${tsVal.toFixed(4)}s drifts by ${delta.toFixed(3)} frames from frame ${frameVal}.`,
              details: { field: key, frame_delta: Number(delta.toFixed(4)) },
            });
          }
        }
      }
    }

    const segLen = endF - startF;
    if (segLen < config.min_duration_frames) {
      violations.push({
        code: 'DURATION_BELOW_MIN',
        severity: 'error',
        clip_id: clipId,
        segment_id: segId,
        message: `Segment '${segId}' length ${segLen} frames is below minimum ${config.min_duration_frames} frames.`,
        details: { duration_frames: segLen, min_duration_frames: config.min_duration_frames },
      });
    } else if (segLen > config.max_duration_frames) {
      violations.push({
        code: 'DURATION_ABOVE_MAX',
        severity: 'error',
        clip_id: clipId,
        segment_id: segId,
        message: `Segment '${segId}' length ${segLen} frames exceeds maximum ${config.max_duration_frames} frames.`,
        details: { duration_frames: segLen, max_duration_frames: config.max_duration_frames },
      });
    }

    const bridgedCuts = hardCuts.filter((c) => startF < c && c < endF);
    if (bridgedCuts.length > 0) {
      violations.push({
        code: 'CUT_BRIDGING_ERROR',
        severity: 'critical',
        clip_id: clipId,
        segment_id: segId,
        message: `Segment '${segId}' [${startF}, ${endF}) bridges across hard camera cut(s) at frame(s) [${bridgedCuts.join(', ')}].`,
        details: { start_frame: startF, end_frame: endF, bridged_cuts: bridgedCuts },
      });
    }

    const isOccluded = Boolean(seg.occluded) || (seg.occlusion_ratio ?? 0) >= 0.3;
    if (isOccluded) {
      const hasLog = occlusionEvents.some(
        (ev) =>
          isExactInt(ev.start_frame) &&
          isExactInt(ev.end_frame) &&
          Math.min(endF, ev.end_frame) >= Math.max(startF, ev.start_frame)
      );
      if (!hasLog) {
        violations.push({
          code: 'UNLOGGED_OCCLUSION_SPAN',
          severity: 'error',
          clip_id: clipId,
          segment_id: segId,
          message: `Segment '${segId}' [${startF}, ${endF}) marks heavy occlusion without a matching entry in 'occlusion_events'.`,
          details: { start_frame: startF, end_frame: endF },
        });
      }
    }
  });

  // Track-level overlaps, duplicates & unlogged occlusion gaps
  const byTrack = new Map<string, Segment[]>();
  for (const seg of validSegments) {
    const key = seg.track_id || 'default';
    const arr = byTrack.get(key) ?? [];
    arr.push(seg);
    byTrack.set(key, arr);
  }

  for (const [trackId, trackSegs] of byTrack.entries()) {
    const ordered = [...trackSegs].sort(
      (a, b) => a.start_frame - b.start_frame || a.end_frame - b.end_frame
    );
    for (let i = 0; i < ordered.length; i++) {
      const a = ordered[i];
      for (let j = i + 1; j < ordered.length; j++) {
        const b = ordered[j];
        if (b.start_frame >= a.end_frame) break;
        const tIoU = computeTemporalIoU(
          a.start_frame,
          a.end_frame,
          b.start_frame,
          b.end_frame
        );
        if (
          a.label === b.label &&
          tIoU >= config.duplicate_temporal_iou_threshold
        ) {
          violations.push({
            code: 'DUPLICATE_SPAN',
            severity: 'critical',
            clip_id: clipId,
            segment_id: b.segment_id,
            message: `Duplicate span: '${a.segment_id}' and '${b.segment_id}' share label '${a.label}' (tIoU=${tIoU.toFixed(2)}).`,
            details: { track_id: trackId, other_segment_id: a.segment_id, temporal_iou: tIoU },
          });
        } else {
          violations.push({
            code: 'OVERLAPPING_SPAN',
            severity: 'error',
            clip_id: clipId,
            segment_id: b.segment_id,
            message: `Overlapping spans on track '${trackId}': '${a.segment_id}' overlaps '${b.segment_id}'.`,
            details: { track_id: trackId, other_segment_id: a.segment_id },
          });
        }
      }
    }

    for (let i = 0; i < ordered.length - 1; i++) {
      const curr = ordered[i];
      const nxt = ordered[i + 1];
      if (nxt.start_frame <= curr.end_frame) continue;
      const gapFrames = nxt.start_frame - curr.end_frame;
      const crossesCut = hardCuts.some(
        (c) => curr.end_frame <= c && c <= nxt.start_frame
      );
      if (
        curr.label === nxt.label &&
        !crossesCut &&
        gapFrames <= config.occlusion_gap_max_frames &&
        !intervalCoveredByOcclusions(curr.end_frame, nxt.start_frame, occlusionEvents)
      ) {
        violations.push({
          code: 'UNLOGGED_OCCLUSION_GAP',
          severity: 'error',
          clip_id: clipId,
          segment_id: curr.segment_id,
          message: `Unlogged ${gapFrames}-frame gap [${curr.end_frame}, ${nxt.start_frame}) between same-label segments '${curr.segment_id}' and '${nxt.segment_id}'.`,
          details: { gap_frames: gapFrames, next_segment_id: nxt.segment_id },
        });
      }
    }
  }

  let segmentMatches: SegmentMatchResult[] = [];
  let classAccuracy: number | null = null;
  let boundaryCompliance: number | null = null;
  let meanTIoU: number | null = null;
  let meanSIoU: number | null = null;

  if (groundTruth) {
    const candidates: Array<{
      score: number;
      gi: number;
      pi: number;
      tIoU: number;
      sIoU: number | null;
    }> = [];
    groundTruth.forEach((gt, gi) => {
      validSegments.forEach((pred, pi) => {
        const tIoU = computeTemporalIoU(
          gt.start_frame,
          gt.end_frame,
          pred.start_frame,
          pred.end_frame
        );
        if (tIoU < config.min_temporal_iou_match) return;
        const sIoU = computeSpatialIoU(gt.bbox, pred.bbox);
        const labelBonus = gt.label === pred.label ? 0.15 : 0;
        const trackBonus =
          (gt.track_id ?? 'default') === (pred.track_id ?? 'default') ? 0.05 : 0;
        const score = tIoU + (sIoU !== null ? 0.25 * sIoU : 0) + labelBonus + trackBonus;
        candidates.push({ score, gi, pi, tIoU, sIoU });
      });
    });

    candidates.sort((a, b) => b.score - a.score);
    const matchedGt = new Map<
      number,
      { pi: number; tIoU: number; sIoU: number | null }
    >();
    const usedPreds = new Set<number>();
    for (const c of candidates) {
      if (matchedGt.has(c.gi) || usedPreds.has(c.pi)) continue;
      matchedGt.set(c.gi, { pi: c.pi, tIoU: c.tIoU, sIoU: c.sIoU });
      usedPreds.add(c.pi);
    }

    let correctClass = 0;
    let boundaryOkCount = 0;
    const tIous: number[] = [];
    const sIous: number[] = [];

    segmentMatches = groundTruth.map((gt, gi) => {
      const m = matchedGt.get(gi);
      if (m) {
        const pred = validSegments[m.pi];
        const startOff = pred.start_frame - gt.start_frame;
        const endOff = pred.end_frame - gt.end_frame;
        const classOk = gt.label === pred.label;
        const boundaryOk =
          Math.abs(startOff) <= config.boundary_tolerance_frames &&
          Math.abs(endOff) <= config.boundary_tolerance_frames;
        if (classOk) correctClass += 1;
        if (boundaryOk) boundaryOkCount += 1;
        tIous.push(m.tIoU);
        if (m.sIoU !== null) sIous.push(m.sIoU);
        return {
          gt_segment_id: gt.segment_id,
          pred_segment_id: pred.segment_id,
          gt_label: gt.label,
          pred_label: pred.label,
          class_match: classOk,
          start_offset_frames: startOff,
          end_offset_frames: endOff,
          boundary_compliant: boundaryOk,
          temporal_iou: m.tIoU,
          spatial_iou: m.sIoU,
        };
      }
      tIous.push(0);
      if (gt.bbox) sIous.push(0);
      return {
        gt_segment_id: gt.segment_id,
        pred_segment_id: null,
        gt_label: gt.label,
        pred_label: null,
        class_match: false,
        start_offset_frames: null,
        end_offset_frames: null,
        boundary_compliant: false,
        temporal_iou: 0,
        spatial_iou: gt.bbox ? 0 : null,
      };
    });

    const denom = Math.max(groundTruth.length, validSegments.length, 1);
    classAccuracy = Number((correctClass / denom).toFixed(6));
    boundaryCompliance = Number((boundaryOkCount / denom).toFixed(6));
    meanTIoU =
      tIous.length > 0
        ? Number((tIous.reduce((a, b) => a + b, 0) / tIous.length).toFixed(6))
        : null;
    meanSIoU =
      sIous.length > 0
        ? Number((sIous.reduce((a, b) => a + b, 0) / sIous.length).toFixed(6))
        : null;

    if (classAccuracy < config.class_accuracy_gate) {
      violations.push({
        code: 'CLASS_ACCURACY_BELOW_GATE',
        severity: 'error',
        clip_id: clipId,
        segment_id: null,
        message: `Class accuracy ${(classAccuracy * 100).toFixed(1)}% is below gate ${(config.class_accuracy_gate * 100).toFixed(1)}%.`,
        details: { class_accuracy: classAccuracy, gate: config.class_accuracy_gate },
      });
    }
    if (boundaryCompliance < config.boundary_compliance_gate) {
      violations.push({
        code: 'BOUNDARY_COMPLIANCE_BELOW_GATE',
        severity: 'error',
        clip_id: clipId,
        segment_id: null,
        message: `Boundary compliance ${(boundaryCompliance * 100).toFixed(1)}% is below gate ${(config.boundary_compliance_gate * 100).toFixed(1)}%.`,
        details: {
          boundary_compliance_rate: boundaryCompliance,
          gate: config.boundary_compliance_gate,
        },
      });
    }
  }

  const hasStructuralErrors = violations.some(
    (v) =>
      v.code !== 'CLASS_ACCURACY_BELOW_GATE' &&
      v.code !== 'BOUNDARY_COMPLIANCE_BELOW_GATE'
  );

  const gates = {
    structural_integrity: !hasStructuralErrors,
    class_accuracy_gate:
      classAccuracy === null || classAccuracy >= config.class_accuracy_gate,
    boundary_compliance_gate:
      boundaryCompliance === null ||
      boundaryCompliance >= config.boundary_compliance_gate,
  };

  return {
    clip_id: clipId,
    fps,
    rubric_version: rubricVersion,
    segment_count: segments.length,
    ground_truth_count: groundTruth ? groundTruth.length : 0,
    violations,
    segment_matches: segmentMatches,
    class_accuracy: classAccuracy,
    boundary_compliance_rate: boundaryCompliance,
    mean_temporal_iou: meanTIoU,
    mean_spatial_iou: meanSIoU,
    gates,
    passed: gates.structural_integrity && gates.class_accuracy_gate && gates.boundary_compliance_gate,
  };
}

export function validateBatch(
  clips: readonly ClipPayload[],
  config: ValidationConfig = DEFAULT_VALIDATION_CONFIG
): BatchValidationSummary {
  const reports = clips.map((c) => validateClip(c, config));
  const violationCounts: Record<string, number> = {};
  let criticalCount = 0;
  let totalViolations = 0;
  let totalGtDenom = 0;
  let totalCorrectClass = 0;
  let totalBoundaryOk = 0;
  const allTIous: number[] = [];
  const allSIous: number[] = [];
  let evaluatedGtClips = 0;

  reports.forEach((report, idx) => {
    for (const v of report.violations) {
      totalViolations += 1;
      violationCounts[v.code] = (violationCounts[v.code] ?? 0) + 1;
      if (v.severity === 'critical') criticalCount += 1;
    }
    if (clips[idx].ground_truth) {
      evaluatedGtClips += 1;
      totalGtDenom += Math.max(report.ground_truth_count, report.segment_count);
      totalCorrectClass += report.segment_matches.filter((m) => m.class_match).length;
      totalBoundaryOk += report.segment_matches.filter(
        (m) => m.boundary_compliant
      ).length;
      for (const m of report.segment_matches) {
        allTIous.push(m.temporal_iou);
        if (m.spatial_iou !== null) allSIous.push(m.spatial_iou);
      }
    }
  });

  const aggClassAcc =
    totalGtDenom > 0 ? Number((totalCorrectClass / totalGtDenom).toFixed(6)) : null;
  const aggBoundaryComp =
    totalGtDenom > 0 ? Number((totalBoundaryOk / totalGtDenom).toFixed(6)) : null;
  const aggTIoU =
    allTIous.length > 0
      ? Number((allTIous.reduce((a, b) => a + b, 0) / allTIous.length).toFixed(6))
      : null;
  const aggSIoU =
    allSIous.length > 0
      ? Number((allSIous.reduce((a, b) => a + b, 0) / allSIous.length).toFixed(6))
      : null;

  const structuralCount = Object.entries(violationCounts).reduce((acc, [code, n]) => {
    if (
      code !== 'CLASS_ACCURACY_BELOW_GATE' &&
      code !== 'BOUNDARY_COMPLIANCE_BELOW_GATE'
    ) {
      return acc + n;
    }
    return acc;
  }, 0);

  const gates = {
    zero_structural_violations: structuralCount === 0,
    class_accuracy_gate:
      aggClassAcc === null || aggClassAcc >= config.class_accuracy_gate,
    boundary_compliance_gate:
      aggBoundaryComp === null ||
      aggBoundaryComp >= config.boundary_compliance_gate,
  };

  const passedClips = reports.filter((r) => r.passed).length;

  return {
    total_clips: reports.length,
    passed_clips: passedClips,
    failed_clips: reports.length - passedClips,
    total_violations: totalViolations,
    critical_violation_count: criticalCount,
    violation_counts_by_code: violationCounts,
    evaluated_gt_clips: evaluatedGtClips,
    aggregate_class_accuracy: aggClassAcc,
    aggregate_boundary_compliance_rate: aggBoundaryComp,
    aggregate_mean_spatial_iou: aggSIoU,
    aggregate_mean_temporal_iou: aggTIoU,
    gates,
    batch_passed:
      gates.zero_structural_violations &&
      gates.class_accuracy_gate &&
      gates.boundary_compliance_gate &&
      reports.every((r) => r.passed),
    clip_reports: reports,
  };
}

export interface SamplingConfig {
  first_n_mandatory: number;
  baseline_rate: number;
  high_risk_rate: number;
  heavy_occlusion_threshold: number;
  rare_classes: string[];
  seed: number;
}

export interface ManifestEntry {
  clip_id: string;
  batch_position: number;
  selection_reason: 'first_10_mandatory' | 'high_risk_oversample' | 'random_baseline';
  priority: 'P0_CALIBRATION' | 'P1_HIGH_RISK' | 'P2_BASELINE';
  risk_slices: string[];
  qa_checklist_focus: string[];
}

export interface SamplingManifest {
  batch_id: string;
  rubric_version: string;
  seed: number;
  summary: {
    total_clips: number;
    selected_clips_count: number;
    overall_sample_rate: number;
    first_10_pool_count: number;
    first_10_selected_count: number;
    first_10_rate: number;
    high_risk_pool_count: number;
    high_risk_selected_count: number;
    high_risk_actual_rate: number;
    baseline_pool_count: number;
    baseline_selected_count: number;
    baseline_actual_rate: number;
    risk_slice_counts: Record<string, number>;
  };
  audit_manifest: ManifestEntry[];
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export function classifyClipRiskSlices(
  clip: ClipPayload,
  heavyOcclusionThreshold = 0.25,
  rareClasses: readonly string[] = ['syringe_draw', 'pipette_dispense', 'emergency_stop']
): string[] {
  const slices: string[] = [];
  if ((clip.hard_cuts ?? []).length > 0) {
    slices.push('hard_cuts');
  }
  const meta = clip.metadata ?? {};
  const segs = clip.segments ?? [];
  const occEvents = clip.occlusion_events ?? [];
  const segHeavy = segs.some(
    (s) => Boolean(s.occluded) || (s.occlusion_ratio ?? 0) >= heavyOcclusionThreshold
  );
  if (
    meta.has_heavy_occlusion ||
    (meta.occlusion_ratio ?? 0) >= heavyOcclusionThreshold ||
    segHeavy ||
    occEvents.length >= 2
  ) {
    slices.push('heavy_occlusions');
  }
  const rareSet = new Set(rareClasses);
  const hasRare =
    segs.some((s) => rareSet.has(s.label)) ||
    (clip.ground_truth ?? []).some((g) => rareSet.has(g.label));
  if (hasRare) {
    slices.push('rare_classes');
  }
  return slices;
}

export function sampleBatch(
  clips: readonly ClipPayload[],
  config: SamplingConfig,
  batchId = 'sample_batch_v1',
  rubricVersion = '2.4.0'
): SamplingManifest {
  const rng = mulberry32(config.seed);
  const total = clips.length;
  const firstN = Math.min(config.first_n_mandatory, total);
  const first10Indices = Array.from({ length: firstN }, (_, i) => i);
  const remainderIndices = Array.from(
    { length: Math.max(0, total - firstN) },
    (_, i) => i + firstN
  );

  const clipSlices = clips.map((c) =>
    classifyClipRiskSlices(
      c,
      config.heavy_occlusion_threshold,
      config.rare_classes
    )
  );

  const highRiskPool = remainderIndices.filter((idx) => clipSlices[idx].length > 0);
  const lowRiskPool = remainderIndices.filter((idx) => clipSlices[idx].length === 0);

  const hrTarget =
    highRiskPool.length > 0 && config.high_risk_rate > 0
      ? Math.max(
          1,
          Math.ceil(Number((highRiskPool.length * config.high_risk_rate).toFixed(9)))
        )
      : 0;

  // Stratified round-robin selection across risk slices
  const buckets: Record<string, number[]> = {
    hard_cuts: [],
    heavy_occlusions: [],
    rare_classes: [],
  };
  for (const idx of highRiskPool) {
    for (const s of clipSlices[idx]) {
      buckets[s].push(idx);
    }
  }
  Object.values(buckets).forEach((b) => shuffleInPlace(b, rng));

  const hrSelected: number[] = [];
  const hrSelectedSet = new Set<number>();
  const sliceOrder = ['hard_cuts', 'heavy_occlusions', 'rare_classes'];
  while (hrSelected.length < hrTarget) {
    let progressed = false;
    for (const sName of sliceOrder) {
      const bucket = buckets[sName];
      while (bucket.length > 0 && hrSelectedSet.has(bucket[0])) {
        bucket.shift();
      }
      if (bucket.length > 0) {
        const chosen = bucket.shift()!;
        hrSelected.push(chosen);
        hrSelectedSet.add(chosen);
        progressed = true;
        if (hrSelected.length >= hrTarget) break;
      }
    }
    if (!progressed) break;
  }
  hrSelected.sort((a, b) => a - b);

  const baselineEligible = remainderIndices.filter((i) => !hrSelectedSet.has(i));
  const baselineTarget =
    baselineEligible.length > 0 && config.baseline_rate > 0
      ? Math.max(
          1,
          Math.ceil(
            Number((baselineEligible.length * config.baseline_rate).toFixed(9))
          )
        )
      : 0;
  const shuffledLow = shuffleInPlace([...lowRiskPool], rng);
  const remHigh = shuffleInPlace(
    highRiskPool.filter((i) => !hrSelectedSet.has(i)),
    rng
  );
  const baselineSelected = [...shuffledLow, ...remHigh]
    .slice(0, baselineTarget)
    .sort((a, b) => a - b);

  const selectionMap: Array<{
    idx: number;
    reason: ManifestEntry['selection_reason'];
    priority: ManifestEntry['priority'];
  }> = [
    ...first10Indices.map((idx) => ({
      idx,
      reason: 'first_10_mandatory' as const,
      priority: 'P0_CALIBRATION' as const,
    })),
    ...hrSelected.map((idx) => ({
      idx,
      reason: 'high_risk_oversample' as const,
      priority: 'P1_HIGH_RISK' as const,
    })),
    ...baselineSelected.map((idx) => ({
      idx,
      reason: 'random_baseline' as const,
      priority: 'P2_BASELINE' as const,
    })),
  ].sort((a, b) => a.idx - b.idx);

  const riskSliceCounts: Record<string, number> = {
    hard_cuts: 0,
    heavy_occlusions: 0,
    rare_classes: 0,
  };

  const auditManifest: ManifestEntry[] = selectionMap.map((item) => {
    const slices = clipSlices[item.idx];
    for (const s of slices) {
      riskSliceCounts[s] = (riskSliceCounts[s] ?? 0) + 1;
    }
    const focus: string[] = [];
    if (item.reason === 'first_10_mandatory') {
      focus.push('full_three_step_scrub_calibration');
    }
    if (slices.includes('hard_cuts')) focus.push('verify_no_hard_cut_bridging');
    if (slices.includes('heavy_occlusions')) {
      focus.push('verify_occlusion_logs_and_split_rules');
    }
    if (slices.includes('rare_classes')) focus.push('verify_rare_class_rubric_criteria');
    if (focus.length === 0) focus.push('spot_check_1s_pre_post_buffers');

    return {
      clip_id: clips[item.idx].clip_id,
      batch_position: item.idx + 1,
      selection_reason: item.reason,
      priority: item.priority,
      risk_slices: slices,
      qa_checklist_focus: focus,
    };
  });

  return {
    batch_id: batchId,
    rubric_version: rubricVersion,
    seed: config.seed,
    summary: {
      total_clips: total,
      selected_clips_count: auditManifest.length,
      overall_sample_rate: total > 0 ? Number((auditManifest.length / total).toFixed(4)) : 0,
      first_10_pool_count: firstN,
      first_10_selected_count: first10Indices.length,
      first_10_rate: firstN > 0 ? 1 : 0,
      high_risk_pool_count: highRiskPool.length,
      high_risk_selected_count: hrSelected.length,
      high_risk_actual_rate:
        highRiskPool.length > 0
          ? Number((hrSelected.length / highRiskPool.length).toFixed(4))
          : 0,
      baseline_pool_count: baselineEligible.length,
      baseline_selected_count: baselineSelected.length,
      baseline_actual_rate:
        baselineEligible.length > 0
          ? Number((baselineSelected.length / baselineEligible.length).toFixed(4))
          : 0,
      risk_slice_counts: riskSliceCounts,
    },
    audit_manifest: auditManifest,
  };
}

export interface ReworkDecisionInput {
  spotAuditSize: number;
  affectedClipsCount: number;
  projectedClassAccuracy: number; // percentage e.g. 96.5
  projectedBoundaryCompliance: number; // percentage e.g. 91.0
  localizedToSliceOrAnnotator: boolean;
}

export interface ReworkDecisionResult {
  recommendation: 'Leave As-Is' | 'Selective Backfill' | 'Full Rework';
  affectedClipRate: number;
  rationale: string;
  nextSteps: string[];
}

export function evaluateReworkDecision(
  input: ReworkDecisionInput
): ReworkDecisionResult {
  const size = Math.max(1, input.spotAuditSize);
  const acr = (input.affectedClipsCount / size) * 100;

  if (
    acr > 20 ||
    input.projectedClassAccuracy < 95 ||
    input.projectedBoundaryCompliance < 88 ||
    (!input.localizedToSliceOrAnnotator && acr >= 15)
  ) {
    return {
      recommendation: 'Full Rework',
      affectedClipRate: Number(acr.toFixed(1)),
      rationale:
        'Defect prevalence exceeds 20% or projected quality falls below recoverable thresholds across non-localized slices.',
      nextSteps: [
        'Quarantine affected batch deliverables before model ingestion.',
        'Bump rubric minor/major version and publish 7-field edge-case rulings.',
        'Conduct mandatory annotator recalibration and enforce 100% QA on first 10 re-labeled clips.',
      ],
    };
  }

  if (
    acr >= 5 ||
    input.projectedClassAccuracy < 98 ||
    input.projectedBoundaryCompliance < 95
  ) {
    return {
      recommendation: 'Selective Backfill',
      affectedClipRate: Number(acr.toFixed(1)),
      rationale:
        'Defect prevalence (5%–20%) or acceptance gate miss is recoverable via targeted slice/annotator backfill without full re-annotation.',
      nextSteps: [
        'Freeze only the affected class, cut, or annotator slice using validator query filters.',
        'Dispatch targeted backfill queue with Positive/Negative frame-rule examples.',
        'Validate patched clips with TemporalQAValidator (--strict) before unfreezing.',
      ],
    };
  }

  return {
    recommendation: 'Leave As-Is',
    affectedClipRate: Number(acr.toFixed(1)),
    rationale:
      'Defect prevalence is below 5% and both >=98% class accuracy and >=95% boundary compliance gates hold.',
    nextSteps: [
      'Log the Seven-Field Edge-Case entry in sops/annotation_qa_playbook.md.',
      'Increment patch rubric version for go-forward batches only.',
      'Monitor the next batch first-10-clips calibration window for drift.',
    ],
  };
}
