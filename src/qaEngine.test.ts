import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  DEFAULT_VALIDATION_CONFIG,
  computeSpatialIoU,
  computeTemporalIoU,
  evaluateReworkDecision,
  sampleBatch,
  validateBatch,
  validateClip,
  type ClipPayload,
} from './qaEngine';

test('validateClip catches cut bridging and passes clean clip', () => {
  const sampleRaw = fs.readFileSync(
    path.resolve(process.cwd(), 'data/sample_annotations.json'),
    'utf-8'
  );
  const parsed = JSON.parse(sampleRaw) as { clips: ClipPayload[] };
  const summary = validateBatch(parsed.clips, DEFAULT_VALIDATION_CONFIG);
  assert.equal(summary.total_clips, 16);

  const clean = summary.clip_reports.find((r) => r.clip_id === 'clip_001_clean_kitchen');
  assert.ok(clean);
  assert.equal(clean.passed, true);
  assert.equal(clean.class_accuracy, 1);

  const cutErr = summary.clip_reports.find(
    (r) => r.clip_id === 'clip_002_cut_bridge_error'
  );
  assert.ok(cutErr);
  assert.equal(cutErr.passed, false);
  assert.ok(cutErr.violations.some((v) => v.code === 'CUT_BRIDGING_ERROR'));
});

test('computeSpatialIoU and computeTemporalIoU match exact geometry', () => {
  const sIoU = computeSpatialIoU([0, 0, 2, 2], [1, 1, 3, 3]);
  assert.ok(sIoU !== null);
  assert.ok(Math.abs(sIoU - 1 / 7) < 1e-5);
  assert.ok(Math.abs(computeTemporalIoU(10, 30, 20, 40) - 1 / 3) < 1e-5);
});

test('sampleBatch selects 100% of first 10 plus high-risk oversample and baseline', () => {
  const sampleRaw = fs.readFileSync(
    path.resolve(process.cwd(), 'data/sample_annotations.json'),
    'utf-8'
  );
  const parsed = JSON.parse(sampleRaw) as { clips: ClipPayload[] };
  const manifest = sampleBatch(parsed.clips, {
    first_n_mandatory: 10,
    baseline_rate: 0.1,
    high_risk_rate: 0.28,
    heavy_occlusion_threshold: 0.25,
    rare_classes: ['syringe_draw', 'pipette_dispense', 'emergency_stop'],
    seed: 42,
  });
  assert.equal(manifest.summary.first_10_selected_count, 10);
  assert.equal(manifest.summary.first_10_rate, 1);
  assert.ok(manifest.summary.high_risk_selected_count >= 1);
  assert.ok(manifest.summary.baseline_selected_count >= 1);
});

test('evaluateReworkDecision routes spot audit thresholds accurately', () => {
  assert.equal(
    evaluateReworkDecision({
      spotAuditSize: 25,
      affectedClipsCount: 1,
      projectedClassAccuracy: 98.8,
      projectedBoundaryCompliance: 96.4,
      localizedToSliceOrAnnotator: true,
    }).recommendation,
    'Leave As-Is'
  );
  assert.equal(
    evaluateReworkDecision({
      spotAuditSize: 25,
      affectedClipsCount: 4,
      projectedClassAccuracy: 97.1,
      projectedBoundaryCompliance: 92.5,
      localizedToSliceOrAnnotator: true,
    }).recommendation,
    'Selective Backfill'
  );
  assert.equal(
    evaluateReworkDecision({
      spotAuditSize: 25,
      affectedClipsCount: 8,
      projectedClassAccuracy: 93.2,
      projectedBoundaryCompliance: 85.0,
      localizedToSliceOrAnnotator: false,
    }).recommendation,
    'Full Rework'
  );
});

test('validateClip rejects unlogged occlusion gap and frame drift', () => {
  const report = validateClip({
    clip_id: 'custom_check',
    fps: 30,
    duration_frames: 200,
    hard_cuts: [],
    rubric_version: '2.4.0',
    occlusion_events: [],
    segments: [
      {
        segment_id: 's1',
        label: 'pour',
        track_id: 'hand',
        start_frame: 10,
        end_frame: 40,
        start_time: 0.5, // drifts by 5 frames
      },
      {
        segment_id: 's2',
        label: 'pour',
        track_id: 'hand',
        start_frame: 48, // 8-frame unlogged gap
        end_frame: 90,
      },
    ],
  });
  assert.ok(report.violations.some((v) => v.code === 'FRAME_ALIGNMENT_ERROR'));
  assert.ok(report.violations.some((v) => v.code === 'UNLOGGED_OCCLUSION_GAP'));
});
