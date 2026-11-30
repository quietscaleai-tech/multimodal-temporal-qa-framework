"""Risk-Stratified QA Batch Sampler for Video & Multimodal Annotation Audits.

Implements production QA sampling policy:
- 100% of the first 10 clips in any batch (early calibration & drift catch)
- 10% random baseline sampling across remaining low-risk / unselected clips
- 25-30% targeted oversampling on high-risk slices:
    1. Hard camera cuts (`hard_cuts`)
    2. Heavy occlusions (`heavy_occlusions`)
    3. Rare event classes (`rare_classes`)

Outputs a deterministic, auditable QA manifest with per-clip selection rationale
and targeted reviewer checklist items.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


DEFAULT_RARE_CLASSES: FrozenSet[str] = frozenset(
    {
        "syringe_draw",
        "pipette_dispense",
        "emergency_stop",
        "defibrillator_pad",
        "micro_suture",
    }
)


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration for risk-stratified QA batch sampling."""

    first_n_mandatory: int = 10
    baseline_rate: float = 0.10
    high_risk_rate: float = 0.28
    heavy_occlusion_threshold: float = 0.25
    rare_classes: FrozenSet[str] = DEFAULT_RARE_CLASSES
    seed: int = 42

    def __post_init__(self) -> None:
        if self.first_n_mandatory < 0:
            raise ValueError("first_n_mandatory must be >= 0.")
        if not 0.0 <= self.baseline_rate <= 1.0:
            raise ValueError("baseline_rate must be within [0.0, 1.0].")
        if not 0.25 <= self.high_risk_rate <= 0.30:
            raise ValueError(
                f"high_risk_rate must be within [0.25, 0.30] per QA SOP, got {self.high_risk_rate}."
            )


@dataclass(frozen=True)
class ManifestEntry:
    """Single selected clip in the QA audit manifest."""

    clip_id: str
    batch_position: int
    selection_reason: str  # "first_10_mandatory" | "high_risk_oversample" | "random_baseline"
    priority: str  # "P0_CALIBRATION" | "P1_HIGH_RISK" | "P2_BASELINE"
    risk_slices: List[str]
    qa_checklist_focus: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SamplingManifest:
    """Structured QA audit manifest and stratum summary."""

    batch_id: str
    rubric_version: str
    generated_at: str
    seed: int
    total_clips: int
    selected_clips_count: int
    overall_sample_rate: float
    first_10_pool_count: int
    first_10_selected_count: int
    first_10_rate: float
    high_risk_pool_count: int
    high_risk_selected_count: int
    high_risk_actual_rate: float
    baseline_pool_count: int
    baseline_selected_count: int
    baseline_actual_rate: float
    risk_slice_counts: Dict[str, int]
    audit_manifest: List[ManifestEntry]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rubric_version": self.rubric_version,
            "generated_at": self.generated_at,
            "seed": self.seed,
            "summary": {
                "total_clips": self.total_clips,
                "selected_clips_count": self.selected_clips_count,
                "overall_sample_rate": self.overall_sample_rate,
                "first_10_pool_count": self.first_10_pool_count,
                "first_10_selected_count": self.first_10_selected_count,
                "first_10_rate": self.first_10_rate,
                "high_risk_pool_count": self.high_risk_pool_count,
                "high_risk_selected_count": self.high_risk_selected_count,
                "high_risk_actual_rate": self.high_risk_actual_rate,
                "baseline_pool_count": self.baseline_pool_count,
                "baseline_selected_count": self.baseline_selected_count,
                "baseline_actual_rate": self.baseline_actual_rate,
                "risk_slice_counts": self.risk_slice_counts,
            },
            "audit_manifest": [entry.to_dict() for entry in self.audit_manifest],
        }


def classify_clip_risk_slices(
    clip: Dict[str, Any],
    heavy_occlusion_threshold: float = 0.25,
    rare_classes: FrozenSet[str] = DEFAULT_RARE_CLASSES,
) -> List[str]:
    """Identify which high-risk QA slices apply to a clip."""
    slices: List[str] = []

    hard_cuts = clip.get("hard_cuts", [])
    if isinstance(hard_cuts, list) and len(hard_cuts) > 0:
        slices.append("hard_cuts")

    metadata = clip.get("metadata", {}) or {}
    segments = clip.get("segments", []) or []
    occlusion_events = clip.get("occlusion_events", []) or []

    clip_occ_ratio = float(metadata.get("occlusion_ratio", 0.0) or 0.0)
    seg_heavy_occ = any(
        bool(s.get("occluded", False))
        or float(s.get("occlusion_ratio", 0.0) or 0.0) >= heavy_occlusion_threshold
        for s in segments
    )
    if (
        bool(metadata.get("has_heavy_occlusion", False))
        or clip_occ_ratio >= heavy_occlusion_threshold
        or seg_heavy_occ
        or len(occlusion_events) >= 2
    ):
        slices.append("heavy_occlusions")

    has_rare_class = any(
        str(s.get("label", "")) in rare_classes for s in segments
    ) or any(
        str(gt.get("label", "")) in rare_classes
        for gt in (clip.get("ground_truth") or [])
    )
    if has_rare_class:
        slices.append("rare_classes")

    return slices


def _build_checklist_focus(risk_slices: Sequence[str], is_first_10: bool) -> List[str]:
    focus: List[str] = []
    if is_first_10:
        focus.append("full_three_step_scrub_calibration")
    if "hard_cuts" in risk_slices:
        focus.append("verify_no_hard_cut_bridging")
    if "heavy_occlusions" in risk_slices:
        focus.append("verify_occlusion_logs_and_split_rules")
    if "rare_classes" in risk_slices:
        focus.append("verify_rare_class_rubric_criteria")
    if not focus:
        focus.append("spot_check_1s_pre_post_buffers")
    return focus


class RiskStratifiedSampler:
    """Selects clips for QA review using batch-position and risk-slice stratification."""

    def __init__(self, config: Optional[SamplingConfig] = None) -> None:
        self.config = config or SamplingConfig()

    def sample_batch(
        self,
        clips: Sequence[Dict[str, Any]],
        batch_id: str = "batch_default",
        rubric_version: str = "2.4.0",
    ) -> SamplingManifest:
        """Select QA audit clips and return a structured SamplingManifest."""
        rng = random.Random(self.config.seed)
        total = len(clips)

        first_n = min(self.config.first_n_mandatory, total)
        first_10_indices = list(range(first_n))
        remainder_indices = list(range(first_n, total))

        clip_slices: Dict[int, List[str]] = {
            idx: classify_clip_risk_slices(
                clip,
                heavy_occlusion_threshold=self.config.heavy_occlusion_threshold,
                rare_classes=self.config.rare_classes,
            )
            for idx, clip in enumerate(clips)
        }

        high_risk_pool = [idx for idx in remainder_indices if len(clip_slices[idx]) > 0]
        low_risk_pool = [idx for idx in remainder_indices if len(clip_slices[idx]) == 0]

        # 25-30% targeted oversampling on high-risk slices (stratified across slices first)
        high_risk_target = (
            max(1, math.ceil(round(len(high_risk_pool) * self.config.high_risk_rate, 9)))
            if high_risk_pool and self.config.high_risk_rate > 0
            else 0
        )
        high_risk_selected = self._select_stratified_high_risk(
            high_risk_pool, clip_slices, high_risk_target, rng
        )
        high_risk_selected_set = set(high_risk_selected)

        # 10% random baseline on remaining non-selected clips (low-risk pool + any non-selected remainder)
        baseline_eligible = [
            idx for idx in remainder_indices if idx not in high_risk_selected_set
        ]
        # Prefer low_risk_pool for baseline clarity; if low_risk_pool exists, sample 10% of baseline_eligible
        baseline_target = (
            max(1, math.ceil(round(len(baseline_eligible) * self.config.baseline_rate, 9)))
            if baseline_eligible and self.config.baseline_rate > 0
            else 0
        )
        # Prioritize low-risk clips first for baseline, then spill into remaining unselected if needed
        shuffled_low = list(low_risk_pool)
        rng.shuffle(shuffled_low)
        remaining_high = [i for i in high_risk_pool if i not in high_risk_selected_set]
        rng.shuffle(remaining_high)
        baseline_ordered = shuffled_low + remaining_high
        baseline_selected = sorted(baseline_ordered[:baseline_target])

        entries: List[ManifestEntry] = []
        risk_slice_counts: Dict[str, int] = {
            "hard_cuts": 0,
            "heavy_occlusions": 0,
            "rare_classes": 0,
        }

        selection_map: List[Tuple[int, str, str]] = []
        for idx in first_10_indices:
            selection_map.append((idx, "first_10_mandatory", "P0_CALIBRATION"))
        for idx in sorted(high_risk_selected):
            selection_map.append((idx, "high_risk_oversample", "P1_HIGH_RISK"))
        for idx in baseline_selected:
            selection_map.append((idx, "random_baseline", "P2_BASELINE"))

        selection_map.sort(key=lambda item: item[0])

        for idx, reason, priority in selection_map:
            clip = clips[idx]
            slices = clip_slices[idx]
            for s_name in slices:
                risk_slice_counts[s_name] = risk_slice_counts.get(s_name, 0) + 1
            entries.append(
                ManifestEntry(
                    clip_id=str(clip.get("clip_id", f"clip_{idx}")),
                    batch_position=idx + 1,
                    selection_reason=reason,
                    priority=priority,
                    risk_slices=slices,
                    qa_checklist_focus=_build_checklist_focus(
                        slices, is_first_10=(reason == "first_10_mandatory")
                    ),
                )
            )

        selected_count = len(entries)
        return SamplingManifest(
            batch_id=batch_id,
            rubric_version=rubric_version,
            generated_at=datetime.now(timezone.utc).isoformat(),
            seed=self.config.seed,
            total_clips=total,
            selected_clips_count=selected_count,
            overall_sample_rate=round(selected_count / total, 4) if total > 0 else 0.0,
            first_10_pool_count=first_n,
            first_10_selected_count=len(first_10_indices),
            first_10_rate=1.0 if first_n > 0 else 0.0,
            high_risk_pool_count=len(high_risk_pool),
            high_risk_selected_count=len(high_risk_selected),
            high_risk_actual_rate=(
                round(len(high_risk_selected) / len(high_risk_pool), 4)
                if high_risk_pool
                else 0.0
            ),
            baseline_pool_count=len(baseline_eligible),
            baseline_selected_count=len(baseline_selected),
            baseline_actual_rate=(
                round(len(baseline_selected) / len(baseline_eligible), 4)
                if baseline_eligible
                else 0.0
            ),
            risk_slice_counts=risk_slice_counts,
            audit_manifest=entries,
        )

    @staticmethod
    def _select_stratified_high_risk(
        high_risk_pool: Sequence[int],
        clip_slices: Dict[int, List[str]],
        target_count: int,
        rng: random.Random,
    ) -> List[int]:
        """Round-robin across risk slices so hard cuts, occlusions, and rare classes are represented."""
        if target_count <= 0 or not high_risk_pool:
            return []

        slice_buckets: Dict[str, List[int]] = {
            "hard_cuts": [],
            "heavy_occlusions": [],
            "rare_classes": [],
        }
        for idx in high_risk_pool:
            for s_name in clip_slices[idx]:
                slice_buckets.setdefault(s_name, []).append(idx)

        for bucket in slice_buckets.values():
            rng.shuffle(bucket)

        selected: List[int] = []
        selected_set: set[int] = set()
        slice_order = ["hard_cuts", "heavy_occlusions", "rare_classes"]

        while len(selected) < target_count:
            progressed = False
            for s_name in slice_order:
                bucket = slice_buckets.get(s_name, [])
                while bucket and bucket[0] in selected_set:
                    bucket.pop(0)
                if bucket:
                    chosen = bucket.pop(0)
                    selected.append(chosen)
                    selected_set.add(chosen)
                    progressed = True
                    if len(selected) >= target_count:
                        break
            if not progressed:
                break

        return sorted(selected)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a risk-stratified QA audit manifest from a clip batch JSON."
    )
    parser.add_argument("input_json", type=Path, help="Path to clip batch JSON file.")
    parser.add_argument("--batch-id", type=str, default="batch_001", help="Batch identifier.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--high-risk-rate",
        type=float,
        default=0.28,
        help="Targeted oversampling rate for high-risk slices (0.25 to 0.30).",
    )
    parser.add_argument(
        "--baseline-rate",
        type=float,
        default=0.10,
        help="Random baseline sampling rate for remaining clips (default 0.10).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the QA manifest JSON.",
    )
    args = parser.parse_args(argv)

    with args.input_json.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    clips = payload if isinstance(payload, list) else list(payload.get("clips", []))
    rubric = (
        payload.get("rubric_version", "2.4.0")
        if isinstance(payload, dict)
        else "2.4.0"
    )
    raw_cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
    rare = frozenset(raw_cfg.get("rare_classes", DEFAULT_RARE_CLASSES))

    cfg = SamplingConfig(
        baseline_rate=args.baseline_rate,
        high_risk_rate=args.high_risk_rate,
        rare_classes=rare,
        seed=args.seed,
    )
    sampler = RiskStratifiedSampler(cfg)
    manifest = sampler.sample_batch(clips, batch_id=args.batch_id, rubric_version=rubric)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
