"""Temporal & Spatial QA Validator for Video Event Localization Annotations.

Validates video annotation payloads against production QA invariants:
- Hard camera cut bridging detection
- Minimum/maximum frame duration and frame-alignment precision
- Overlapping / duplicate event span detection
- Unlogged occlusion gap and unlogged occluded segment detection
- Spatial IoU and temporal boundary compliance against gold-standard ground truth
- Quantitative acceptance gate enforcement (>=98% class accuracy, >=95% boundary compliance)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ValidationConfig:
    """Thresholds and acceptance gates for temporal QA validation."""

    min_duration_frames: int = 6
    max_duration_frames: int = 900
    boundary_tolerance_frames: int = 2
    frame_alignment_epsilon_frames: float = 0.05
    min_spatial_iou_match: float = 0.50
    min_temporal_iou_match: float = 0.30
    occlusion_gap_max_frames: int = 15
    class_accuracy_gate: float = 0.98
    boundary_compliance_gate: float = 0.95
    expected_rubric_version: Optional[str] = None
    duplicate_temporal_iou_threshold: float = 0.90


@dataclass(frozen=True)
class ValidationViolation:
    """Single structural or rubric violation detected during clip validation."""

    code: str
    severity: str  # "critical" | "error" | "warning"
    clip_id: str
    segment_id: Optional[str]
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SegmentMatchResult:
    """Comparison record between a predicted segment and gold-standard ground truth."""

    gt_segment_id: str
    pred_segment_id: Optional[str]
    gt_label: str
    pred_label: Optional[str]
    class_match: bool
    start_offset_frames: Optional[int]
    end_offset_frames: Optional[int]
    boundary_compliant: bool
    temporal_iou: float
    spatial_iou: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClipValidationReport:
    """Complete validation output for a single video clip."""

    clip_id: str
    fps: float
    rubric_version: str
    segment_count: int
    ground_truth_count: int
    violations: List[ValidationViolation]
    segment_matches: List[SegmentMatchResult]
    class_accuracy: Optional[float]
    boundary_compliance_rate: Optional[float]
    mean_temporal_iou: Optional[float]
    mean_spatial_iou: Optional[float]
    gates: Dict[str, bool]
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "fps": self.fps,
            "rubric_version": self.rubric_version,
            "segment_count": self.segment_count,
            "ground_truth_count": self.ground_truth_count,
            "violations": [v.to_dict() for v in self.violations],
            "segment_matches": [m.to_dict() for m in self.segment_matches],
            "class_accuracy": self.class_accuracy,
            "boundary_compliance_rate": self.boundary_compliance_rate,
            "mean_temporal_iou": self.mean_temporal_iou,
            "mean_spatial_iou": self.mean_spatial_iou,
            "gates": self.gates,
            "passed": self.passed,
        }


@dataclass
class BatchValidationSummary:
    """Aggregate QA metrics and gate checks across a batch of clips."""

    total_clips: int
    passed_clips: int
    failed_clips: int
    total_violations: int
    critical_violation_count: int
    violation_counts_by_code: Dict[str, int]
    evaluated_gt_clips: int
    aggregate_class_accuracy: Optional[float]
    aggregate_boundary_compliance_rate: Optional[float]
    aggregate_mean_spatial_iou: Optional[float]
    aggregate_mean_temporal_iou: Optional[float]
    gates: Dict[str, bool]
    batch_passed: bool
    clip_reports: List[ClipValidationReport]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_clips": self.total_clips,
            "passed_clips": self.passed_clips,
            "failed_clips": self.failed_clips,
            "total_violations": self.total_violations,
            "critical_violation_count": self.critical_violation_count,
            "violation_counts_by_code": self.violation_counts_by_code,
            "evaluated_gt_clips": self.evaluated_gt_clips,
            "aggregate_class_accuracy": self.aggregate_class_accuracy,
            "aggregate_boundary_compliance_rate": self.aggregate_boundary_compliance_rate,
            "aggregate_mean_spatial_iou": self.aggregate_mean_spatial_iou,
            "aggregate_mean_temporal_iou": self.aggregate_mean_temporal_iou,
            "gates": self.gates,
            "batch_passed": self.batch_passed,
            "clip_reports": [r.to_dict() for r in self.clip_reports],
        }


def compute_spatial_iou(
    bbox_a: Optional[Sequence[float]],
    bbox_b: Optional[Sequence[float]],
) -> Optional[float]:
    """Compute 2D Intersection-over-Union for [x1, y1, x2, y2] bounding boxes."""
    if bbox_a is None or bbox_b is None:
        return None
    if len(bbox_a) != 4 or len(bbox_b) != 4:
        raise ValueError("Bounding boxes must contain exactly 4 coordinates [x1, y1, x2, y2].")

    ax1, ay1, ax2, ay2 = [float(v) for v in bbox_a]
    bx1, by1, bx2, by2 = [float(v) for v in bbox_b]

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return round(inter_area / union_area, 6)


def compute_temporal_iou(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> float:
    """Compute 1D temporal Intersection-over-Union for half-open [start, end) intervals."""
    len_a = max(0, end_a - start_a)
    len_b = max(0, end_b - start_b)
    if len_a == 0 or len_b == 0:
        return 0.0
    inter = max(0, min(end_a, end_b) - max(start_a, start_b))
    union = len_a + len_b - inter
    if union <= 0:
        return 0.0
    return round(inter / union, 6)


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _interval_covered_by_occlusions(
    gap_start: int,
    gap_end: int,
    occlusion_events: Sequence[Dict[str, Any]],
) -> bool:
    """Return True if [gap_start, gap_end) is fully or substantially covered by logged occlusions."""
    if gap_end <= gap_start:
        return True
    gap_len = gap_end - gap_start
    covered = 0
    # Merge overlapping occlusion intervals that intersect the gap
    intervals: List[Tuple[int, int]] = []
    for ev in occlusion_events:
        o_start = ev.get("start_frame")
        o_end = ev.get("end_frame")
        if _is_exact_int(o_start) and _is_exact_int(o_end) and o_end > o_start:
            inter_s = max(gap_start, o_start)
            inter_e = min(gap_end, o_end)
            if inter_e > inter_s:
                intervals.append((inter_s, inter_e))
    if not intervals:
        return False
    intervals.sort()
    merged_s, merged_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= merged_e:
            merged_e = max(merged_e, e)
        else:
            covered += merged_e - merged_s
            merged_s, merged_e = s, e
    covered += merged_e - merged_s
    return covered >= gap_len


class TemporalQAValidator:
    """Production QA validator for video event localization annotations."""

    def __init__(self, config: Optional[ValidationConfig] = None) -> None:
        self.config = config or ValidationConfig()

    def validate_clip(self, clip: Dict[str, Any]) -> ClipValidationReport:
        """Validate a single clip payload and evaluate gold-standard acceptance gates."""
        clip_id = str(clip.get("clip_id", "<unknown>"))
        fps_raw = clip.get("fps", 0.0)
        fps = float(fps_raw) if isinstance(fps_raw, (int, float)) else 0.0
        duration_frames = clip.get("duration_frames")
        rubric_version = str(clip.get("rubric_version", "")).strip()
        hard_cuts = sorted(
            [int(c) for c in clip.get("hard_cuts", []) if _is_exact_int(c)]
        )
        segments: List[Dict[str, Any]] = list(clip.get("segments", []))
        occlusion_events: List[Dict[str, Any]] = list(clip.get("occlusion_events", []))
        ground_truth: Optional[List[Dict[str, Any]]] = clip.get("ground_truth")

        violations: List[ValidationViolation] = []

        # 1. Clip-level schema and rubric checks
        if fps <= 0.0 or math.isnan(fps):
            violations.append(
                ValidationViolation(
                    code="INVALID_FPS",
                    severity="critical",
                    clip_id=clip_id,
                    segment_id=None,
                    message=f"Clip fps must be > 0, got {fps_raw!r}.",
                )
            )

        if not rubric_version:
            violations.append(
                ValidationViolation(
                    code="MISSING_RUBRIC_VERSION",
                    severity="critical",
                    clip_id=clip_id,
                    segment_id=None,
                    message="Clip is missing required 'rubric_version'.",
                )
            )
        elif (
            self.config.expected_rubric_version is not None
            and rubric_version != self.config.expected_rubric_version
        ):
            violations.append(
                ValidationViolation(
                    code="RUBRIC_VERSION_MISMATCH",
                    severity="error",
                    clip_id=clip_id,
                    segment_id=None,
                    message=(
                        f"Expected rubric_version '{self.config.expected_rubric_version}', "
                        f"found '{rubric_version}'."
                    ),
                    details={
                        "expected": self.config.expected_rubric_version,
                        "actual": rubric_version,
                    },
                )
            )

        # 2. Per-segment checks: frame alignment, duration bounds, hard-cut bridging, occlusion logging
        valid_segments: List[Dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            seg_id = str(seg.get("segment_id", f"seg_{idx}"))
            start_f = seg.get("start_frame")
            end_f = seg.get("end_frame")

            if not _is_exact_int(start_f) or not _is_exact_int(end_f):
                violations.append(
                    ValidationViolation(
                        code="FRAME_ALIGNMENT_ERROR",
                        severity="critical",
                        clip_id=clip_id,
                        segment_id=seg_id,
                        message=(
                            f"Segment '{seg_id}' must use integer frame boundaries; "
                            f"got start_frame={start_f!r}, end_frame={end_f!r}."
                        ),
                        details={"start_frame": start_f, "end_frame": end_f},
                    )
                )
                continue

            if start_f < 0 or end_f <= start_f or (
                _is_exact_int(duration_frames) and end_f > duration_frames
            ):
                violations.append(
                    ValidationViolation(
                        code="INVALID_FRAME_RANGE",
                        severity="critical",
                        clip_id=clip_id,
                        segment_id=seg_id,
                        message=(
                            f"Segment '{seg_id}' has out-of-bounds or inverted range "
                            f"[{start_f}, {end_f}) for duration_frames={duration_frames}."
                        ),
                        details={
                            "start_frame": start_f,
                            "end_frame": end_f,
                            "duration_frames": duration_frames,
                        },
                    )
                )
                continue

            valid_segments.append({**seg, "segment_id": seg_id})

            # Frame-alignment check against optional float timestamps
            if fps > 0.0:
                for ts_key, frame_val in (("start_time", start_f), ("end_time", end_f)):
                    if ts_key in seg and seg[ts_key] is not None:
                        ts_val = float(seg[ts_key])
                        frame_delta = abs(ts_val * fps - frame_val)
                        if frame_delta > self.config.frame_alignment_epsilon_frames:
                            violations.append(
                                ValidationViolation(
                                    code="FRAME_ALIGNMENT_ERROR",
                                    severity="error",
                                    clip_id=clip_id,
                                    segment_id=seg_id,
                                    message=(
                                        f"Segment '{seg_id}' {ts_key}={ts_val:.4f}s maps to "
                                        f"frame {ts_val * fps:.3f} at {fps} fps, drifting by "
                                        f"{frame_delta:.3f} frames from integer frame {frame_val}."
                                    ),
                                    details={
                                        "field": ts_key,
                                        "timestamp": ts_val,
                                        "frame_index": frame_val,
                                        "fps": fps,
                                        "frame_delta": round(frame_delta, 4),
                                    },
                                )
                            )

            # Duration bounds
            seg_len = end_f - start_f
            if seg_len < self.config.min_duration_frames:
                violations.append(
                    ValidationViolation(
                        code="DURATION_BELOW_MIN",
                        severity="error",
                        clip_id=clip_id,
                        segment_id=seg_id,
                        message=(
                            f"Segment '{seg_id}' length {seg_len} frames is below minimum "
                            f"{self.config.min_duration_frames} frames."
                        ),
                        details={
                            "duration_frames": seg_len,
                            "min_duration_frames": self.config.min_duration_frames,
                        },
                    )
                )
            elif seg_len > self.config.max_duration_frames:
                violations.append(
                    ValidationViolation(
                        code="DURATION_ABOVE_MAX",
                        severity="error",
                        clip_id=clip_id,
                        segment_id=seg_id,
                        message=(
                            f"Segment '{seg_id}' length {seg_len} frames exceeds maximum "
                            f"{self.config.max_duration_frames} frames."
                        ),
                        details={
                            "duration_frames": seg_len,
                            "max_duration_frames": self.config.max_duration_frames,
                        },
                    )
                )

            # Hard camera cut bridging check: cut c is bridged iff start < c < end
            bridged_cuts = [c for c in hard_cuts if start_f < c < end_f]
            if bridged_cuts:
                violations.append(
                    ValidationViolation(
                        code="CUT_BRIDGING_ERROR",
                        severity="critical",
                        clip_id=clip_id,
                        segment_id=seg_id,
                        message=(
                            f"Segment '{seg_id}' [{start_f}, {end_f}) bridges across "
                            f"hard camera cut(s) at frame(s) {bridged_cuts}."
                        ),
                        details={
                            "start_frame": start_f,
                            "end_frame": end_f,
                            "bridged_cuts": bridged_cuts,
                        },
                    )
                )

            # Unlogged occluded segment check
            is_occluded = bool(seg.get("occluded", False)) or (
                float(seg.get("occlusion_ratio", 0.0)) >= 0.30
            )
            if is_occluded:
                has_overlap_log = any(
                    _is_exact_int(ev.get("start_frame"))
                    and _is_exact_int(ev.get("end_frame"))
                    and min(end_f, ev["end_frame"]) >= max(start_f, ev["start_frame"])
                    for ev in occlusion_events
                )
                if not has_overlap_log:
                    violations.append(
                        ValidationViolation(
                            code="UNLOGGED_OCCLUSION_SPAN",
                            severity="error",
                            clip_id=clip_id,
                            segment_id=seg_id,
                            message=(
                                f"Segment '{seg_id}' [{start_f}, {end_f}) marks heavy occlusion "
                                "without a matching entry in 'occlusion_events'."
                            ),
                            details={"start_frame": start_f, "end_frame": end_f},
                        )
                    )

        # 3. Overlapping / duplicate spans and unlogged occlusion gaps
        by_track: Dict[str, List[Dict[str, Any]]] = {}
        for seg in valid_segments:
            track_key = str(seg.get("track_id", "default"))
            by_track.setdefault(track_key, []).append(seg)

        for track_id, track_segs in by_track.items():
            ordered = sorted(
                track_segs,
                key=lambda s: (int(s["start_frame"]), int(s["end_frame"])),
            )
            for i in range(len(ordered)):
                a = ordered[i]
                a_start, a_end = int(a["start_frame"]), int(a["end_frame"])
                a_label = str(a.get("label", ""))

                for j in range(i + 1, len(ordered)):
                    b = ordered[j]
                    b_start, b_end = int(b["start_frame"]), int(b["end_frame"])
                    b_label = str(b.get("label", ""))
                    if b_start >= a_end:
                        break

                    # Overlap detected on same track
                    t_iou = compute_temporal_iou(a_start, a_end, b_start, b_end)
                    if (
                        a_label == b_label
                        and t_iou >= self.config.duplicate_temporal_iou_threshold
                    ):
                        violations.append(
                            ValidationViolation(
                                code="DUPLICATE_SPAN",
                                severity="critical",
                                clip_id=clip_id,
                                segment_id=b["segment_id"],
                                message=(
                                    f"Duplicate span: '{a['segment_id']}' [{a_start}, {a_end}) and "
                                    f"'{b['segment_id']}' [{b_start}, {b_end}) share label "
                                    f"'{a_label}' (tIoU={t_iou:.2f})."
                                ),
                                details={
                                    "track_id": track_id,
                                    "other_segment_id": a["segment_id"],
                                    "temporal_iou": t_iou,
                                },
                            )
                        )
                    else:
                        violations.append(
                            ValidationViolation(
                                code="OVERLAPPING_SPAN",
                                severity="error",
                                clip_id=clip_id,
                                segment_id=b["segment_id"],
                                message=(
                                    f"Overlapping spans on track '{track_id}': "
                                    f"'{a['segment_id']}' [{a_start}, {a_end}) overlaps "
                                    f"'{b['segment_id']}' [{b_start}, {b_end})."
                                ),
                                details={
                                    "track_id": track_id,
                                    "other_segment_id": a["segment_id"],
                                    "overlap_frames": min(a_end, b_end) - max(a_start, b_start),
                                },
                            )
                        )

            # Check consecutive gaps on same track & label (within a single shot)
            for i in range(len(ordered) - 1):
                curr = ordered[i]
                nxt = ordered[i + 1]
                curr_end = int(curr["end_frame"])
                nxt_start = int(nxt["start_frame"])
                if nxt_start <= curr_end:
                    continue
                gap_frames = nxt_start - curr_end
                crosses_cut = any(curr_end <= c <= nxt_start for c in hard_cuts)
                if (
                    str(curr.get("label", "")) == str(nxt.get("label", ""))
                    and not crosses_cut
                    and gap_frames <= self.config.occlusion_gap_max_frames
                    and not _interval_covered_by_occlusions(
                        curr_end, nxt_start, occlusion_events
                    )
                ):
                    violations.append(
                        ValidationViolation(
                            code="UNLOGGED_OCCLUSION_GAP",
                            severity="error",
                            clip_id=clip_id,
                            segment_id=curr["segment_id"],
                            message=(
                                f"Unlogged {gap_frames}-frame gap [{curr_end}, {nxt_start}) between "
                                f"same-label segments '{curr['segment_id']}' and '{nxt['segment_id']}' "
                                "without a hard cut or occlusion_events entry."
                            ),
                            details={
                                "track_id": track_id,
                                "gap_start_frame": curr_end,
                                "gap_end_frame": nxt_start,
                                "gap_frames": gap_frames,
                                "next_segment_id": nxt["segment_id"],
                            },
                        )
                    )

        # 4. Gold-standard comparison & acceptance gate evaluation
        segment_matches: List[SegmentMatchResult] = []
        class_accuracy: Optional[float] = None
        boundary_compliance_rate: Optional[float] = None
        mean_temporal_iou: Optional[float] = None
        mean_spatial_iou: Optional[float] = None

        if ground_truth is not None:
            segment_matches, metrics = self._evaluate_against_ground_truth(
                valid_segments, ground_truth
            )
            class_accuracy = metrics["class_accuracy"]
            boundary_compliance_rate = metrics["boundary_compliance_rate"]
            mean_temporal_iou = metrics["mean_temporal_iou"]
            mean_spatial_iou = metrics["mean_spatial_iou"]

            if class_accuracy < self.config.class_accuracy_gate:
                violations.append(
                    ValidationViolation(
                        code="CLASS_ACCURACY_BELOW_GATE",
                        severity="error",
                        clip_id=clip_id,
                        segment_id=None,
                        message=(
                            f"Class accuracy {class_accuracy:.2%} is below acceptance gate "
                            f"{self.config.class_accuracy_gate:.2%}."
                        ),
                        details={
                            "class_accuracy": class_accuracy,
                            "gate": self.config.class_accuracy_gate,
                        },
                    )
                )

            if boundary_compliance_rate < self.config.boundary_compliance_gate:
                violations.append(
                    ValidationViolation(
                        code="BOUNDARY_COMPLIANCE_BELOW_GATE",
                        severity="error",
                        clip_id=clip_id,
                        segment_id=None,
                        message=(
                            f"Boundary compliance {boundary_compliance_rate:.2%} is below "
                            f"acceptance gate {self.config.boundary_compliance_gate:.2%}."
                        ),
                        details={
                            "boundary_compliance_rate": boundary_compliance_rate,
                            "gate": self.config.boundary_compliance_gate,
                        },
                    )
                )

        has_structural_errors = any(
            v.code
            not in {
                "CLASS_ACCURACY_BELOW_GATE",
                "BOUNDARY_COMPLIANCE_BELOW_GATE",
            }
            for v in violations
        )

        gates = {
            "structural_integrity": not has_structural_errors,
            "class_accuracy_gate": (
                True
                if class_accuracy is None
                else class_accuracy >= self.config.class_accuracy_gate
            ),
            "boundary_compliance_gate": (
                True
                if boundary_compliance_rate is None
                else boundary_compliance_rate >= self.config.boundary_compliance_gate
            ),
        }
        passed = all(gates.values())

        return ClipValidationReport(
            clip_id=clip_id,
            fps=fps,
            rubric_version=rubric_version,
            segment_count=len(segments),
            ground_truth_count=len(ground_truth) if ground_truth is not None else 0,
            violations=violations,
            segment_matches=segment_matches,
            class_accuracy=class_accuracy,
            boundary_compliance_rate=boundary_compliance_rate,
            mean_temporal_iou=mean_temporal_iou,
            mean_spatial_iou=mean_spatial_iou,
            gates=gates,
            passed=passed,
        )

    def _evaluate_against_ground_truth(
        self,
        predictions: Sequence[Dict[str, Any]],
        ground_truth: Sequence[Dict[str, Any]],
    ) -> Tuple[List[SegmentMatchResult], Dict[str, Optional[float]]]:
        """Match predictions to ground truth and compute temporal/spatial compliance metrics."""
        if not ground_truth and not predictions:
            return [], {
                "class_accuracy": 1.0,
                "boundary_compliance_rate": 1.0,
                "mean_temporal_iou": 1.0,
                "mean_spatial_iou": 1.0,
            }

        # Score all (gt_idx, pred_idx) candidate pairs
        candidates: List[Tuple[float, int, int, float, Optional[float]]] = []
        for gi, gt in enumerate(ground_truth):
            g_start = int(gt["start_frame"])
            g_end = int(gt["end_frame"])
            g_bbox = gt.get("bbox")
            for pi, pred in enumerate(predictions):
                p_start = int(pred["start_frame"])
                p_end = int(pred["end_frame"])
                t_iou = compute_temporal_iou(g_start, g_end, p_start, p_end)
                if t_iou < self.config.min_temporal_iou_match:
                    continue
                s_iou = compute_spatial_iou(g_bbox, pred.get("bbox"))
                label_bonus = 0.15 if gt.get("label") == pred.get("label") else 0.0
                track_bonus = (
                    0.05
                    if gt.get("track_id", "default") == pred.get("track_id", "default")
                    else 0.0
                )
                score = t_iou + (0.25 * s_iou if s_iou is not None else 0.0) + label_bonus + track_bonus
                candidates.append((score, gi, pi, t_iou, s_iou))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_gt: Dict[int, Tuple[int, float, Optional[float]]] = {}
        used_preds: set[int] = set()
        for _, gi, pi, t_iou, s_iou in candidates:
            if gi in matched_gt or pi in used_preds:
                continue
            matched_gt[gi] = (pi, t_iou, s_iou)
            used_preds.add(pi)

        matches: List[SegmentMatchResult] = []
        correct_class_count = 0
        boundary_compliant_count = 0
        t_ious: List[float] = []
        s_ious: List[float] = []

        for gi, gt in enumerate(ground_truth):
            gt_id = str(gt.get("segment_id", f"gt_{gi}"))
            gt_label = str(gt.get("label", ""))
            g_start = int(gt["start_frame"])
            g_end = int(gt["end_frame"])

            if gi in matched_gt:
                pi, t_iou, s_iou = matched_gt[gi]
                pred = predictions[pi]
                pred_id = str(pred.get("segment_id", f"pred_{pi}"))
                pred_label = str(pred.get("label", ""))
                p_start = int(pred["start_frame"])
                p_end = int(pred["end_frame"])
                start_offset = p_start - g_start
                end_offset = p_end - g_end
                class_ok = gt_label == pred_label
                boundary_ok = (
                    abs(start_offset) <= self.config.boundary_tolerance_frames
                    and abs(end_offset) <= self.config.boundary_tolerance_frames
                )
                if class_ok:
                    correct_class_count += 1
                if boundary_ok:
                    boundary_compliant_count += 1
                t_ious.append(t_iou)
                if s_iou is not None:
                    s_ious.append(s_iou)

                matches.append(
                    SegmentMatchResult(
                        gt_segment_id=gt_id,
                        pred_segment_id=pred_id,
                        gt_label=gt_label,
                        pred_label=pred_label,
                        class_match=class_ok,
                        start_offset_frames=start_offset,
                        end_offset_frames=end_offset,
                        boundary_compliant=boundary_ok,
                        temporal_iou=t_iou,
                        spatial_iou=s_iou,
                    )
                )
            else:
                t_ious.append(0.0)
                if gt.get("bbox") is not None:
                    s_ious.append(0.0)
                matches.append(
                    SegmentMatchResult(
                        gt_segment_id=gt_id,
                        pred_segment_id=None,
                        gt_label=gt_label,
                        pred_label=None,
                        class_match=False,
                        start_offset_frames=None,
                        end_offset_frames=None,
                        boundary_compliant=False,
                        temporal_iou=0.0,
                        spatial_iou=0.0 if gt.get("bbox") is not None else None,
                    )
                )

        denom = max(len(ground_truth), len(predictions), 1)
        class_accuracy = round(correct_class_count / denom, 6)
        boundary_compliance = round(boundary_compliant_count / denom, 6)
        mean_t_iou = round(sum(t_ious) / len(t_ious), 6) if t_ious else None
        mean_s_iou = round(sum(s_ious) / len(s_ious), 6) if s_ious else None

        return matches, {
            "class_accuracy": class_accuracy,
            "boundary_compliance_rate": boundary_compliance,
            "mean_temporal_iou": mean_t_iou,
            "mean_spatial_iou": mean_s_iou,
        }

    def validate_batch(self, clips: Sequence[Dict[str, Any]]) -> BatchValidationSummary:
        """Validate a full batch of clips and compute aggregate acceptance gates."""
        reports = [self.validate_clip(c) for c in clips]
        violation_counts: Dict[str, int] = {}
        critical_count = 0
        total_violations = 0

        total_gt_denom = 0
        total_correct_class = 0
        total_boundary_ok = 0
        all_t_ious: List[float] = []
        all_s_ious: List[float] = []
        evaluated_gt_clips = 0

        for idx, report in enumerate(reports):
            for v in report.violations:
                total_violations += 1
                violation_counts[v.code] = violation_counts.get(v.code, 0) + 1
                if v.severity == "critical":
                    critical_count += 1

            raw_clip = clips[idx]
            gt_list = raw_clip.get("ground_truth")
            if gt_list is not None:
                evaluated_gt_clips += 1
                denom = max(report.ground_truth_count, report.segment_count)
                total_gt_denom += denom
                total_correct_class += sum(1 for m in report.segment_matches if m.class_match)
                total_boundary_ok += sum(
                    1 for m in report.segment_matches if m.boundary_compliant
                )
                for m in report.segment_matches:
                    all_t_ious.append(m.temporal_iou)
                    if m.spatial_iou is not None:
                        all_s_ious.append(m.spatial_iou)

        agg_class_acc = (
            round(total_correct_class / total_gt_denom, 6)
            if total_gt_denom > 0
            else None
        )
        agg_boundary_comp = (
            round(total_boundary_ok / total_gt_denom, 6)
            if total_gt_denom > 0
            else None
        )
        agg_t_iou = (
            round(sum(all_t_ious) / len(all_t_ious), 6) if all_t_ious else None
        )
        agg_s_iou = (
            round(sum(all_s_ious) / len(all_s_ious), 6) if all_s_ious else None
        )

        structural_violations = sum(
            count
            for code, count in violation_counts.items()
            if code
            not in {"CLASS_ACCURACY_BELOW_GATE", "BOUNDARY_COMPLIANCE_BELOW_GATE"}
        )

        gates = {
            "zero_structural_violations": structural_violations == 0,
            "class_accuracy_gate": (
                True
                if agg_class_acc is None
                else agg_class_acc >= self.config.class_accuracy_gate
            ),
            "boundary_compliance_gate": (
                True
                if agg_boundary_comp is None
                else agg_boundary_comp >= self.config.boundary_compliance_gate
            ),
        }
        batch_passed = all(gates.values()) and all(r.passed for r in reports)
        passed_clips = sum(1 for r in reports if r.passed)

        return BatchValidationSummary(
            total_clips=len(reports),
            passed_clips=passed_clips,
            failed_clips=len(reports) - passed_clips,
            total_violations=total_violations,
            critical_violation_count=critical_count,
            violation_counts_by_code=dict(sorted(violation_counts.items())),
            evaluated_gt_clips=evaluated_gt_clips,
            aggregate_class_accuracy=agg_class_acc,
            aggregate_boundary_compliance_rate=agg_boundary_comp,
            aggregate_mean_spatial_iou=agg_s_iou,
            aggregate_mean_temporal_iou=agg_t_iou,
            gates=gates,
            batch_passed=batch_passed,
            clip_reports=reports,
        )


def load_annotations_payload(path: Path) -> Tuple[List[Dict[str, Any]], ValidationConfig]:
    """Load clips and optional config block from a JSON dataset file."""
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, list):
        return payload, ValidationConfig()

    clips = list(payload.get("clips", []))
    raw_cfg = payload.get("config", {})
    rubric = payload.get("rubric_version")
    cfg = ValidationConfig(
        min_duration_frames=int(raw_cfg.get("min_duration_frames", 6)),
        max_duration_frames=int(raw_cfg.get("max_duration_frames", 900)),
        boundary_tolerance_frames=int(raw_cfg.get("boundary_tolerance_frames", 2)),
        frame_alignment_epsilon_frames=float(
            raw_cfg.get("frame_alignment_epsilon_frames", 0.05)
        ),
        min_spatial_iou_match=float(raw_cfg.get("min_spatial_iou_match", 0.50)),
        min_temporal_iou_match=float(raw_cfg.get("min_temporal_iou_match", 0.30)),
        occlusion_gap_max_frames=int(raw_cfg.get("occlusion_gap_max_frames", 15)),
        class_accuracy_gate=float(raw_cfg.get("class_accuracy_gate", 0.98)),
        boundary_compliance_gate=float(raw_cfg.get("boundary_compliance_gate", 0.95)),
        expected_rubric_version=rubric,
    )
    return clips, cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate multimodal temporal video event annotations against QA gates."
    )
    parser.add_argument(
        "input_json",
        type=Path,
        help="Path to JSON file containing a clip batch ('clips' list or array of clips).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full JSON validation report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code (1) if any acceptance gate or clip fails.",
    )
    args = parser.parse_args(argv)

    clips, cfg = load_annotations_payload(args.input_json)
    validator = TemporalQAValidator(cfg)
    summary = validator.validate_batch(clips)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    print(json.dumps(summary.to_dict(), indent=2))
    if args.strict and not summary.batch_passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
