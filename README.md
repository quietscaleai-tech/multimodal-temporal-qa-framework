# `multimodal-temporal-qa-framework`

Production-grade Python and Markdown framework for **video/multimodal event localization QA**, **frame-accurate temporal boundary validation**, **risk-stratified batch auditing**, and **rubric change governance**.

---

## QA & Rubric Governance Workflow

```text
  [Raw Annotated Batch]
           |
           v
  +------------------------------------------------------------------+
  | 1. Automated Structural & Compliance Gate                        |
  |    python -m src.temporal_qa_validator data/sample_annotations   |
  |    - Hard camera cut bridging (start < cut < end)                |
  |    - Integer frame alignment & [min, max] frame duration         |
  |    - Duplicate/overlapping spans & unlogged occlusion gaps       |
  |    - Spatial IoU & temporal offset vs gold standard              |
  +------------------------------------------------------------------+
           |
           v
  +------------------------------------------------------------------+
  | 2. Risk-Stratified QA Batch Sampler                              |
  |    python -m src.risk_stratified_sampler data/sample_annotations |
  |    - 100% of first 10 clips in every batch (P0 calibration)      |
  |    - 25-30% targeted oversampling on high-risk slices            |
  |      (hard_cuts | heavy_occlusions | rare_classes)               |
  |    - 10% random baseline across remaining batch clips            |
  +------------------------------------------------------------------+
           |
           v
  +------------------------------------------------------------------+
  | 3. Human Three-Step Scrubbing SOP (sops/annotation_qa_playbook)  |
  |    Step 1: Macro Pass (1.5x-2.0x)                                |
  |    Step 2: Single-Frame Isolation (half-open [start, end))       |
  |    Step 3: 1-Second Pre/Post Buffer Check (+/- fps frames)       |
  +------------------------------------------------------------------+
           |
           +--> Defect Rate < 5%  --> Leave As-Is + Log 7-Field Edge Case
           +--> Defect Rate 5-20% --> Selective Backfill (Targeted Slice)
           +--> Defect Rate > 20% --> Full Rework + Rubric Bump + Re-Calibrate
```

---

## Production QA Acceptance Gates

| Gate | Threshold | Failure Code(s) |
| :--- | :--- | :--- |
| **Class Accuracy** | `>= 98.0%` | `CLASS_ACCURACY_BELOW_GATE` |
| **Temporal Boundary Compliance** (`±2` frames) | `>= 95.0%` | `BOUNDARY_COMPLIANCE_BELOW_GATE` |
| **Hard Camera Cut Integrity** | `0` bridging segments | `CUT_BRIDGING_ERROR` |
| **Frame Alignment & Duration** (`6–900` frames) | `0` violations | `FRAME_ALIGNMENT_ERROR`, `DURATION_BELOW_MIN`, `DURATION_ABOVE_MAX` |
| **Span & Occlusion Hygiene** | `0` duplicates/unlogged gaps | `DUPLICATE_SPAN`, `OVERLAPPING_SPAN`, `UNLOGGED_OCCLUSION_GAP` |
| **Spatial IoU vs Gold Truth** | `>= 0.50` match floor (`>= 0.75` mean target) | Reported per segment match |

---

## Repository Structure

```text
multimodal-temporal-qa-framework/
├── README.md
├── pyproject.toml
├── data/
│   └── sample_annotations.json      # 16 synthetic clips (clean, cut-bridge, drift, occlusion, batch)
├── sops/
│   └── annotation_qa_playbook.md    # 3-step scrubbing, 7-field edge-case schema, rework matrix
├── src/
│   ├── __init__.py
│   ├── temporal_qa_validator.py     # Structural validator, IoU scorer & acceptance gate engine
│   └── risk_stratified_sampler.py   # 100% first-10 + 10% baseline + 25-30% high-risk sampler
└── tests/
    └── test_temporal_qa.py          # Full pytest & unittest suite
```

---

## Quickstart Commands

### 1. Run the Automated Test Suite
```bash
# Using pytest
pytest -v

# Or using Python standard library unittest (zero external dependencies)
python3 -m unittest discover -s tests -v
```

### 2. Validate Video Annotations Against Acceptance Gates
```bash
# Print full per-clip and batch JSON validation report
python3 -m src.temporal_qa_validator data/sample_annotations.json

# Enforce hard CI gate (exits with status 1 if any gate fails)
python3 -m src.temporal_qa_validator data/sample_annotations.json --strict
```

### 3. Generate a Risk-Stratified QA Audit Manifest
```bash
python3 -m src.risk_stratified_sampler data/sample_annotations.json \
  --batch-id batch_2026_11 \
  --high-risk-rate 0.28 \
  --baseline-rate 0.10 \
  --seed 42
```
