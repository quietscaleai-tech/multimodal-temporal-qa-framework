"""Comprehensive pytest / unittest suite for TemporalQAValidator and RiskStratifiedSampler."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any, Dict

from src.risk_stratified_sampler import (
    RiskStratifiedSampler,
    SamplingConfig,
    classify_clip_risk_slices,
)
from src.temporal_qa_validator import (
    TemporalQAValidator,
    ValidationConfig,
    compute_spatial_iou,
    compute_temporal_iou,
    load_annotations_payload,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASET_PATH = REPO_ROOT / "data" / "sample_annotations.json"


def _make_clean_clip(clip_id: str = "clean_test_clip") -> Dict[str, Any]:
    return {
        "clip_id": clip_id,
        "fps": 30.0,
        "duration_frames": 300,
        "hard_cuts": [150],
        "rubric_version": "2.4.0",
        "occlusion_events": [],
        "segments": [
            {
                "segment_id": "s1",
                "label": "pick_knife",
                "track_id": "right_hand",
                "start_frame": 30,
                "end_frame": 150,
                "start_time": 1.0,
                "end_time": 5.0,
                "bbox": [0.2, 0.2, 0.5, 0.6],
            },
            {
                "segment_id": "s2",
                "label": "pick_knife",
                "track_id": "right_hand",
                "start_frame": 150,
                "end_frame": 220,
                "start_time": 5.0,
                "end_time": 220 / 30.0,
                "bbox": [0.3, 0.2, 0.6, 0.6],
            },
        ],
        "ground_truth": [
            {
                "segment_id": "gt1",
                "label": "pick_knife",
                "track_id": "right_hand",
                "start_frame": 30,
                "end_frame": 150,
                "bbox": [0.2, 0.2, 0.5, 0.6],
            },
            {
                "segment_id": "gt2",
                "label": "pick_knife",
                "track_id": "right_hand",
                "start_frame": 151,
                "end_frame": 219,
                "bbox": [0.31, 0.21, 0.59, 0.59],
            },
        ],
    }


class TestTemporalQAValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = TemporalQAValidator(
            ValidationConfig(expected_rubric_version="2.4.0")
        )

    def test_clean_clip_passes_all_acceptance_gates(self) -> None:
        clip = _make_clean_clip()
        report = self.validator.validate_clip(clip)
        self.assertTrue(report.passed)
        self.assertEqual(report.violations, [])
        self.assertEqual(report.class_accuracy, 1.0)
        self.assertEqual(report.boundary_compliance_rate, 1.0)
        self.assertGreater(report.mean_spatial_iou or 0.0, 0.85)

    def test_flags_hard_camera_cut_bridging(self) -> None:
        clip = _make_clean_clip("cut_bridge_clip")
        clip["segments"] = [
            {
                "segment_id": "bridging_seg",
                "label": "tighten_bolt",
                "track_id": "left_hand",
                "start_frame": 120,
                "end_frame": 180,
                "start_time": 4.0,
                "end_time": 6.0,
                "bbox": [0.2, 0.2, 0.5, 0.5],
            }
        ]
        clip["ground_truth"] = None
        report = self.validator.validate_clip(clip)
        codes = {v.code for v in report.violations}
        self.assertIn("CUT_BRIDGING_ERROR", codes)
        self.assertFalse(report.passed)

    def test_enforces_min_max_duration_and_frame_alignment(self) -> None:
        clip = _make_clean_clip("duration_alignment_clip")
        clip["hard_cuts"] = []
        clip["duration_frames"] = 1200
        clip["ground_truth"] = None
        clip["segments"] = [
            {
                "segment_id": "too_short",
                "label": "tap",
                "track_id": "t1",
                "start_frame": 10,
                "end_frame": 14,  # 4 frames < min 6
                "start_time": 10 / 30.0,
                "end_time": 14 / 30.0,
            },
            {
                "segment_id": "too_long",
                "label": "hold",
                "track_id": "t2",
                "start_frame": 20,
                "end_frame": 980,  # 960 frames > max 900
                "start_time": 20 / 30.0,
                "end_time": 980 / 30.0,
            },
            {
                "segment_id": "drifted_timestamp",
                "label": "wipe",
                "track_id": "t3",
                "start_frame": 30,
                "end_frame": 90,
                "start_time": 1.05,  # 31.5 frames -> 1.5 frame misalignment
                "end_time": 3.0,
            },
        ]
        report = self.validator.validate_clip(clip)
        codes = {v.code for v in report.violations}
        self.assertIn("DURATION_BELOW_MIN", codes)
        self.assertIn("DURATION_ABOVE_MAX", codes)
        self.assertIn("FRAME_ALIGNMENT_ERROR", codes)
        self.assertFalse(report.passed)

    def test_detects_overlapping_duplicate_spans_and_unlogged_occlusion_gaps(self) -> None:
        clip = _make_clean_clip("overlap_occlusion_clip")
        clip["hard_cuts"] = []
        clip["ground_truth"] = None
        clip["segments"] = [
            {
                "segment_id": "s1",
                "label": "syringe_draw",
                "track_id": "right_hand",
                "start_frame": 20,
                "end_frame": 100,
                "bbox": [0.2, 0.2, 0.5, 0.5],
            },
            {
                "segment_id": "s1_dup",
                "label": "syringe_draw",
                "track_id": "right_hand",
                "start_frame": 21,
                "end_frame": 99,
                "bbox": [0.2, 0.2, 0.5, 0.5],
            },
            {
                "segment_id": "s2_partial_overlap",
                "label": "cap_vial",
                "track_id": "right_hand",
                "start_frame": 80,
                "end_frame": 140,
                "bbox": [0.2, 0.2, 0.5, 0.5],
            },
            {
                "segment_id": "s3_after_unlogged_gap",
                "label": "cap_vial",
                "track_id": "right_hand",
                "start_frame": 150,  # 10-frame gap [140, 150) with no occlusion log
                "end_frame": 210,
                "occluded": True,
                "occlusion_ratio": 0.40,
                "bbox": [0.2, 0.2, 0.5, 0.5],
            },
        ]
        report = self.validator.validate_clip(clip)
        codes = {v.code for v in report.violations}
        self.assertIn("DUPLICATE_SPAN", codes)
        self.assertIn("OVERLAPPING_SPAN", codes)
        self.assertIn("UNLOGGED_OCCLUSION_GAP", codes)
        self.assertIn("UNLOGGED_OCCLUSION_SPAN", codes)

    def test_logged_occlusion_event_clears_gap_violation(self) -> None:
        clip = _make_clean_clip("logged_occ_clip")
        clip["hard_cuts"] = []
        clip["ground_truth"] = None
        clip["occlusion_events"] = [
            {"start_frame": 100, "end_frame": 112, "reason": "mast_pass"}
        ]
        clip["segments"] = [
            {
                "segment_id": "s1",
                "label": "scan_parcel",
                "track_id": "worker_1",
                "start_frame": 30,
                "end_frame": 100,
                "occluded": True,
                "occlusion_ratio": 0.35,
            },
            {
                "segment_id": "s2",
                "label": "scan_parcel",
                "track_id": "worker_1",
                "start_frame": 112,
                "end_frame": 190,
            },
        ]
        report = self.validator.validate_clip(clip)
        codes = {v.code for v in report.violations}
        self.assertNotIn("UNLOGGED_OCCLUSION_GAP", codes)
        self.assertNotIn("UNLOGGED_OCCLUSION_SPAN", codes)
        self.assertTrue(report.passed)

    def test_spatial_and_temporal_iou_and_acceptance_gates(self) -> None:
        self.assertAlmostEqual(
            compute_spatial_iou([0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]) or 0.0,
            1.0 / 7.0,
            places=5,
        )
        self.assertAlmostEqual(compute_temporal_iou(10, 30, 20, 40), 1.0 / 3.0, places=5)

        clip = _make_clean_clip("drift_gate_clip")
        clip["hard_cuts"] = []
        # Drift boundaries by 6 frames (> tolerance 2) and wrong label on s2
        clip["segments"][0]["start_frame"] = 36
        clip["segments"][0]["start_time"] = 36 / 30.0
        clip["segments"][1]["label"] = "wrong_label"
        report = self.validator.validate_clip(clip)
        self.assertEqual(report.class_accuracy, 0.5)
        self.assertEqual(report.boundary_compliance_rate, 0.5)
        self.assertFalse(report.gates["class_accuracy_gate"])
        self.assertFalse(report.gates["boundary_compliance_gate"])
        self.assertFalse(report.passed)

    def test_sample_dataset_exercises_clean_and_error_cases(self) -> None:
        clips, cfg = load_annotations_payload(SAMPLE_DATASET_PATH)
        validator = TemporalQAValidator(cfg)
        summary = validator.validate_batch(clips)

        self.assertEqual(summary.total_clips, 16)
        by_id = {r.clip_id: r for r in summary.clip_reports}

        # Clean clip passes all gates
        self.assertTrue(by_id["clip_001_clean_kitchen"].passed)
        self.assertEqual(by_id["clip_001_clean_kitchen"].class_accuracy, 1.0)
        self.assertEqual(by_id["clip_001_clean_kitchen"].boundary_compliance_rate, 1.0)

        # Cut-bridging clip fails with CUT_BRIDGING_ERROR
        cut_codes = {v.code for v in by_id["clip_002_cut_bridge_error"].violations}
        self.assertIn("CUT_BRIDGING_ERROR", cut_codes)
        self.assertFalse(by_id["clip_002_cut_bridge_error"].passed)

        # Boundary drift clip fails boundary compliance and frame alignment
        drift_codes = {v.code for v in by_id["clip_003_boundary_drift"].violations}
        self.assertIn("BOUNDARY_COMPLIANCE_BELOW_GATE", drift_codes)
        self.assertIn("FRAME_ALIGNMENT_ERROR", drift_codes)

        # Overlap & occlusion clip fails duplicate span, duration below min, and unlogged occlusion
        occ_codes = {v.code for v in by_id["clip_004_overlap_and_occlusion"].violations}
        self.assertIn("DUPLICATE_SPAN", occ_codes)
        self.assertIn("DURATION_BELOW_MIN", occ_codes)
        self.assertIn("UNLOGGED_OCCLUSION_SPAN", occ_codes)


class TestRiskStratifiedSampler(unittest.TestCase):
    def test_sampling_policy_first_10_plus_baseline_and_high_risk(self) -> None:
        with SAMPLE_DATASET_PATH.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        clips = payload["clips"]

        sampler = RiskStratifiedSampler(
            SamplingConfig(
                first_n_mandatory=10,
                baseline_rate=0.10,
                high_risk_rate=0.28,
                seed=42,
            )
        )
        manifest = sampler.sample_batch(clips, batch_id="sample_batch_v1")

        self.assertEqual(manifest.first_10_selected_count, 10)
        self.assertEqual(manifest.first_10_rate, 1.0)

        # Verify every one of the first 10 clips is included with first_10_mandatory
        first_10_ids = {c["clip_id"] for c in clips[:10]}
        selected_first_10 = {
            e.clip_id
            for e in manifest.audit_manifest
            if e.selection_reason == "first_10_mandatory"
        }
        self.assertEqual(selected_first_10, first_10_ids)

        # Verify high-risk oversampling and baseline selections on clips[10:]
        self.assertGreaterEqual(manifest.high_risk_selected_count, 1)
        self.assertGreaterEqual(manifest.baseline_selected_count, 1)
        self.assertGreaterEqual(manifest.high_risk_actual_rate, 0.25)

    def test_large_batch_rates_match_25_to_30_high_risk_and_10_baseline(self) -> None:
        # Construct 110 clips: first 10 mandatory, then 50 high-risk and 50 low-risk
        clips = []
        for i in range(10):
            clips.append({"clip_id": f"init_{i}", "hard_cuts": [], "segments": [{"label": "walk"}]})
        for i in range(50):
            slice_type = i % 3
            if slice_type == 0:
                clips.append({"clip_id": f"hr_{i}", "hard_cuts": [100], "segments": [{"label": "walk"}]})
            elif slice_type == 1:
                clips.append({
                    "clip_id": f"hr_{i}",
                    "hard_cuts": [],
                    "metadata": {"occlusion_ratio": 0.45},
                    "segments": [{"label": "walk"}],
                })
            else:
                clips.append({"clip_id": f"hr_{i}", "hard_cuts": [], "segments": [{"label": "syringe_draw"}]})
        for i in range(50):
            clips.append({"clip_id": f"lr_{i}", "hard_cuts": [], "segments": [{"label": "walk"}]})

        sampler = RiskStratifiedSampler(
            SamplingConfig(first_n_mandatory=10, baseline_rate=0.10, high_risk_rate=0.28, seed=7)
        )
        manifest = sampler.sample_batch(clips, batch_id="scale_test")
        self.assertEqual(manifest.first_10_selected_count, 10)
        self.assertEqual(manifest.high_risk_pool_count, 50)
        # ceil(50 * 0.28) = 14 -> 28%
        self.assertEqual(manifest.high_risk_selected_count, 14)
        self.assertTrue(0.25 <= manifest.high_risk_actual_rate <= 0.30)
        # Remaining unselected = 100 - 14 = 86; ceil(86 * 0.10) = 9
        self.assertEqual(manifest.baseline_selected_count, 9)
        # All three risk slices represented in selected high-risk entries
        hr_entries = [e for e in manifest.audit_manifest if e.selection_reason == "high_risk_oversample"]
        covered_slices = {s for e in hr_entries for s in e.risk_slices}
        self.assertEqual(covered_slices, {"hard_cuts", "heavy_occlusions", "rare_classes"})

    def test_invalid_high_risk_rate_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SamplingConfig(high_risk_rate=0.15)

    def test_classify_clip_risk_slices(self) -> None:
        slices = classify_clip_risk_slices(
            {
                "hard_cuts": [120],
                "metadata": {"occlusion_ratio": 0.35},
                "segments": [{"label": "emergency_stop"}],
            }
        )
        self.assertEqual(slices, ["hard_cuts", "heavy_occlusions", "rare_classes"])


if __name__ == "__main__":
    unittest.main()
