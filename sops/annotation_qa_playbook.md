# Multimodal Temporal Annotation QA Playbook

**Document ID:** `SOP-QA-TEMP-2.4`  
**Effective Rubric Version:** `2.4.0`  
**Owner:** Multimodal Data Operations & Annotation Quality Engineering  
**Applies To:** Video event localization, temporal action segmentation, and spatial-temporal tracking pipelines

---

## 1. Purpose & Production Acceptance Gates

This playbook governs frame-accurate quality assurance for multimodal video event localization datasets. Every delivered batch must pass both automated structural validation (`src/temporal_qa_validator.py`) and human risk-stratified scrubbing (`src/risk_stratified_sampler.py`) before ingestion into model training or evaluation splits.

| Quality Gate | Metric Definition | Production Threshold | Enforcement Mode |
| :--- | :--- | :--- | :--- |
| **Class Accuracy** | Exact label match ratio against gold-standard ground truth (penalizing false positives and missed events) | **>= 98.0%** | Hard batch blocker |
| **Temporal Boundary Compliance** | Fraction of segments whose `start_frame` and `end_frame` are both within `±2` frames of gold truth | **>= 95.0%** | Hard batch blocker |
| **Hard Camera Cut Integrity** | Count of labeled intervals satisfying `start_frame < cut_frame < end_frame` | **0 violations** | Critical auto-reject |
| **Frame Alignment & Duration** | Integer frame bounds, timestamp drift `<= 0.05` frames, duration within `[6, 900]` frames | **0 violations** | Critical auto-reject |
| **Duplicate & Overlap Hygiene** | Unjustified overlapping spans or duplicate events on the same `track_id` | **0 violations** | Auto-reject |
| **Occlusion Accountability** | Heavy occlusions (`>= 30%`) and short same-label gaps (`<= 15` frames) logged in `occlusion_events` | **100% logged** | Error flag -> QA review |
| **Spatial Grounding (IoU)** | Mean 2D bounding-box IoU against gold standard (`>= 0.50` floor per matched segment) | **>= 0.75 mean** | Advisory / Spot-audit |

---

## 2. The Three-Step Scrubbing Workflow

Every clip selected in the QA manifest (100% of the first 10 clips in a batch, 25–30% of high-risk slices, and 10% random baseline) **must** be inspected using the following three-pass protocol. Annotators and QA reviewers must never rely solely on continuous 1.0x playback.

### Step 1: Macro Pass (`1.5x–2.0x` Playback)
**Objective:** Establish scene topology, shot cuts, actor tracks, and gross rubric compliance before inspecting micro-boundaries.

1. Watch the entire clip end-to-end at `1.5x` (dense multi-actor scenes) or `2.0x` (single-actor bench scenes).
2. Verify that every **hard camera cut** (dissolve < 3 frames, splice, angle switch) is recorded in `hard_cuts` and that **no segment timeline bar crosses a cut marker**.
3. Inventory all active `track_id` entities (`left_hand`, `right_hand`, `worker_01`) and confirm label taxonomy matches `rubric_version`.
4. Flag any obvious missing actions, hallucinated spans, duplicate labels stacked on the same interval, or unlogged periods where the primary effector leaves frame or becomes occluded.

### Step 2: Single-Frame Isolation (`Frame-by-Frame Stepping`)
**Objective:** Lock `start_frame` and `end_frame` to deterministic kinematic/semantic criteria under the half-open interval convention `[start_frame, end_frame)`.

1. Jump to each candidate segment onset and step frame-by-frame (`←` / `→`, or `,` / `.`).
2. **Onset (`start_frame`)**: Locate the *first* frame where the action's physical contact, tool engagement, or unmistakable state transition begins (not merely reaching toward the object unless the rubric explicitly defines `reach` as part of the action).
3. **Offset (`end_frame`)**: Locate the *first* frame **after** the action completes (release of contact, tool withdrawal, or neutral rest state). Under half-open `[start_frame, end_frame)` indexing, `duration_frames = end_frame - start_frame`.
4. **Hard-Cut Boundary Rule**: If an action is ongoing when a hard cut occurs at frame `c`, the pre-cut segment **must** terminate at `end_frame = c`, and the post-cut continuation **must** open a new segment at `start_frame = c` (if still visually verifiable on the new shot).
5. **Spatial Keyframe Check**: Inspect bounding boxes at three anchor frames—`start_frame`, `midpoint`, and `end_frame - 1`—confirming tight enclosure of the active effector + manipulated object without background bleed.

### Step 3: 1-Second Pre/Post Buffer Check (`±fps` Frame Audit)
**Objective:** Catch subtle temporal bleed, hesitant false starts, premature cutoffs, and unlogged micro-occlusions around boundaries.

1. For every segment boundary, scrub a **`1.0`-second pre-onset buffer** (`[start_frame - round(fps), start_frame)`) at `0.5x` or frame-stepped speed:
   - Did the true physical engagement actually start earlier (false late onset)?
   - Was a brief `2–5` frame hesitation included inside the label (false early onset)?
2. Scrub a **`1.0`-second post-offset buffer** (`[end_frame, end_frame + round(fps))`):
   - Did the annotator clip the tail of the action early while the hand/tool was still completing the motion?
   - If the same label resumes within `<= 15` frames (`<= 0.5s` at 30 fps) without a camera cut, verify whether an occlusion occurred and ensure an `occlusion_events` record explains the gap—or merge the segments if no occlusion took place.

---

## 3. Seven-Field Edge-Case Documentation Schema

Whenever an ambiguous visual pattern recurs across `>= 2` clips or causes annotator disagreement, QA leads must log it using the **Seven-Field Edge-Case Schema** below before updating the rubric or issuing backfill instructions.

### Schema Definition

| # | Field Name | Type | Requirement |
| :--- | :--- | :--- | :--- |
| 1 | `edge_case_id` | `string` | Immutable identifier (`EC-YYYY-NNN`). |
| 2 | `rubric_version` | `string` | Semantic version where this ruling takes effect (e.g., `2.4.0`). |
| 3 | `trigger_condition` | `string` | Observable visual, kinematic, or temporal condition that triggers the rule. |
| 4 | `affected_classes_and_slices` | `object` | List of labels, camera types, or risk slices (`hard_cuts`, `heavy_occlusions`, `rare_classes`). |
| 5 | `positive_rule` | `string` | **"Do This"** — exact frame-level action, boundary convention, and worked frame example. |
| 6 | `negative_rule` | `string` | **"Do Not Do This"** — explicit anti-pattern and why it corrupts model training/evaluation. |
| 7 | `audit_verification_check` | `string` | Automated validator rule ID or spot-audit query verifying compliance across batches. |

### Populated Production Edge Cases

#### Edge Case 1: `EC-2026-001` — Action Ongoing Across Hard Camera Cut
1. **`edge_case_id`**: `EC-2026-001`
2. **`rubric_version`**: `2.4.0`
3. **`trigger_condition`**: A continuous manipulation event (e.g., `tighten_bolt`, `slice_vegetable`) is visibly active across frame `c - 1` (Shot A) and frame `c` (Shot B), where `c` is a hard camera cut in `hard_cuts`.
4. **`affected_classes_and_slices`**: All temporal action classes; `hard_cuts` risk slice.
5. **`positive_rule` ("Do This")**: Split the event cleanly at the cut frame `c`. Terminate Shot A segment at `end_frame = c` (`[110, 150)`) and open a new Shot B segment at `start_frame = c` (`[150, 195)`), provided the action remains identifiable on Shot B for `>= 6` frames. Re-anchor the spatial `bbox` to Shot B's camera perspective on frame `c`.
6. **`negative_rule` ("Do Not Do This")**: Do **not** label a single continuous interval `[110, 195)` across frame `150`. Bridging a hard cut invalidates optical-flow features, pairs mismatched bounding-box coordinates from Shot A with Shot B frames, and triggers `CUT_BRIDGING_ERROR`.
7. **`audit_verification_check`**: `TemporalQAValidator` enforces `not (start_frame < c < end_frame)` for all `c in hard_cuts` (`0` violations permitted).

#### Edge Case 2: `EC-2026-002` — Transient Foreground Occlusion During Active Manipulation
1. **`edge_case_id`**: `EC-2026-002`
2. **`rubric_version`**: `2.4.0`
3. **`trigger_condition`**: A foreground object or bystander occludes `>= 30%` of the active effector/target for `4–15` frames (`<= 0.5s` at 30 fps) mid-action, without a hard camera cut.
4. **`affected_classes_and_slices`**: `scan_parcel`, `lift_crate`, `syringe_draw`; `heavy_occlusions` risk slice.
5. **`positive_rule` ("Do This")**: When visual confirmation of the manipulation is lost during heavy occlusion (`>= 30%`), split the label at the first fully occluded frame (`[50, 140)`), record `{start_frame: 140, end_frame: 152, reason: "forklift_mast_pass"}` in `occlusion_events`, and resume the second segment (`[152, 250)`) on the first clear re-emergence frame.
6. **`negative_rule` ("Do Not Do This")**: Do **not** leave an unexplained `1–15` frame gap between two same-label segments without logging `occlusion_events`, and do **not** guess hidden hand coordinates inside a `100%` occluded frame. Unlogged gaps trigger `UNLOGGED_OCCLUSION_GAP`.
7. **`audit_verification_check`**: `TemporalQAValidator` checks every same-track, same-label gap `<= 15` frames against `occlusion_events` coverage (`UNLOGGED_OCCLUSION_GAP`, `UNLOGGED_OCCLUSION_SPAN`).

#### Edge Case 3: `EC-2026-003` — Anticipatory Reach vs. True Action Onset (`pipette_dispense` / `syringe_draw`)
1. **`edge_case_id`**: `EC-2026-003`
2. **`rubric_version`**: `2.4.0`
3. **`trigger_condition`**: Actor moves hand/tool toward the target container for `6–18` frames before plunger contact or tip immersion occurs.
4. **`affected_classes_and_slices`**: `pipette_dispense`, `syringe_draw`, `emergency_stop`; `rare_classes` risk slice.
5. **`positive_rule` ("Do This")**: Set `start_frame` to the exact frame where the pipette tip enters the target vessel or thumb depresses the plunger/stop button, verified via the Step 3 `1`-second pre-onset buffer check. Ensure segment duration is `>= 6` frames.
6. **`negative_rule` ("Do Not Do This")**: Do **not** include idle transport or empty-air approach frames in `pipette_dispense` (`start_frame` drifting 5–10 frames early), and do **not** emit sub-6-frame micro-fragments (`DURATION_BELOW_MIN`).
7. **`audit_verification_check`**: `TemporalQAValidator` enforces `abs(pred.start_frame - gt.start_frame) <= 2` (`BOUNDARY_COMPLIANCE_BELOW_GATE` if batch compliance `< 95%`) and `duration >= 6` frames.

---

## 4. Mid-Project Rework Decision Matrix

When a rubric clarification, edge-case ruling, or systematic annotator drift emerges mid-project, **never** immediately trigger a full dataset rework—nor blindly ignore it. Execute a **stratified 20–30 clip spot audit** across active annotators, recent batches, and high-risk slices, then apply the matrix below.

### Stratified Spot-Audit Protocol (20–30 Clips)
1. Sample **25 clips** (minimum 20, maximum 30) stratified as:
   - **10 clips** matching the suspected edge case or high-risk slice (`hard_cuts`, `heavy_occlusions`, or `rare_classes`).
   - **10 clips** drawn proportionally across all active annotator IDs (`>= 2` clips per annotator).
   - **5–10 clips** from earlier completed batches to test backward contamination.
2. Run `TemporalQAValidator` + Three-Step Scrubbing against updated gold-standard criteria.
3. Compute:
   - **Affected Clip Rate (`ACR`)**: `%` of audited clips exhibiting the defect.
   - **Projected Class Accuracy (`CA`)** and **Boundary Compliance (`BC`)** on the audited cohort.
   - **Error Localization**: Whether errors cluster on specific classes/annotators/cuts or distribute uniformly.

### Decision Matrix: Leave As-Is vs. Selective Backfill vs. Full Rework

| Evaluation Dimension | **Leave As-Is** (Document & Go-Forward) | **Selective Backfill** (Targeted Patch Queue) | **Full Rework** (Batch Quarantine & Re-Label) |
| :--- | :--- | :--- | :--- |
| **Spot-Audit Prevalence (`ACR`, 20–30 clips)** | `< 5%` (`0–1` of 25 clips affected) | `5% – 20%` (`2–5` of 25 clips affected) | `> 20%` (`>= 6` of 25 clips affected) |
| **Projected Acceptance Gates** | `CA >= 98.0%` **and** `BC >= 95.0%` still hold | `CA` in `95.0%–97.9%` **or** `BC` in `88.0%–94.9%`, recoverable via slice filter | `CA < 95.0%` **or** `BC < 88.0%` **or** systemic cut-bridging (`> 2%` clips) |
| **Error Topology** | Isolated random noise; no single class or cut slice systematically skewed | Localized to `<= 2` classes, `1–2` annotators, or a queryable structural pattern (e.g., `hard_cuts` overlaps) | Systemic cross-class boundary drift, wrong taxonomy interpretation, or unqueryable omissions |
| **Operational Action** | Log `edge_case_id` in playbook; bump minor/patch rubric (`2.4.0 -> 2.4.1`); enforce on **new** batches only | Freeze affected slice; generate filtered backfill queue via metadata/validator query; run 100% QA on first 10 patched clips | Quarantine delivered batches; bump major/minor rubric (`2.4.0 -> 2.5.0`); mandatory team recalibration before re-annotation |
| **Downstream ML Impact** | Within label-smoothing tolerance; zero measurable eval distortion | High if concentrated on rare classes or eval splits; isolated backfill restores >= 98% / >= 95% gates | Severe temporal bleed / label corruption; training on unfixed data degrades localization mAP |
| **Typical Cost & SLA** | `< 2` engineering hours; `0` day delivery slip | `15%–25%` of original annotation cost; `1–2` day targeted sprint | `80%–100%` re-annotation cost; requires executive sign-off & SLA reset |

### Post-Decision Execution Checklist
- [ ] Record the 20–30 clip spot-audit results alongside the `rubric_version` changelog entry.
- [ ] Update `ValidationConfig` thresholds or automated checks if a new structural invariant was introduced.
- [ ] For **Selective Backfill** or **Full Rework**, reset the sampler's **first-10-clips 100% QA gate** on the first post-recalibration batch to confirm zero recurrence.
