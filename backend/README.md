# Glome Home Tour — Backend Reconstruction & Ingestion Engine

**Glome Home Tour Backend** is an automated high-precision spatial compute pipeline that ingests smartphone sensor captures (Camera2 RGB video + 60 Hz ARCore VIO trajectory) and reconstructs MLS-compliant digital listing assets:
1. **Interactive 2D/3D Gaussian Splatting (2DGS) Web Walkthrough** ($\le 25\text{ MB}$ compressed).
2. **Automated Vector Floor Plan** with metric dimensions and room square meterage.
3. **Synthetic 4K 360° Equirectangular Panoramas** synthesized from semantic centroids.

---

## 1. Repository Structure

Source code under `backend/` is organized into **numbered pipeline-stage folders**, ordered to
match the actual data flow from a raw capture to a refined mesh. Each folder is a flat
collection of modules (no nested subpackages) importing each other by bare module name — see
"Cross-stage imports" below for why.

```
backend/
├── 00_ingestion/           # Ingestion (quality gate, blur/exposure filter, VIO sync)
│                            #   moved directly on-device in mobile app; retained for standalone tools
├── 01_poses_refinment/      # Step 1: Image-only COLMAP structure-from-motion (spatial candidate pairing),
│                            #   metric scale calibration -> sparse/ baseline (preserves 100% of images)
├── 02_depth_estimation/      # Step 2: Registered-only sliding-window depth estimation, validation,
│                            #   and dense cloud generation; optional post-Phase-2 recovery is diagnostic
├── 03_FastGS_DNSplatter/    # Step 3: gsplat training with depth and normal supervision
│   ├── scene/                #   shared COLMAP readers for stages 01 and 02
│   ├── gsplat_train.py       #   training and checkpoint export
│   └── gsplat_gfx1200.patch #   ROCm 7.1 / gfx1200 kernel changes for AMD gsplat
├── Utilities/               # cross-stage tooling, not itself a pipeline step
│   ├── pipeline_paths.py               # sys.path bootstrap (see below)
│   ├── run_full_benchmark.py            # end-to-end benchmark spanning multiple stages
│   ├── worker/                           # RQ queue consumer / GPU job runner
│   └── third_party/                       # vendored deps (e.g. depth_anything_3)
├── tests/                            # top-level test suite (pytest `testpaths`)
├── scenes/                            # per-scene capture archives & pipeline output (see §6)
├── conftest.py                         # bootstraps sys.path for pytest collection
└── pipeline_paths.py -> Utilities/pipeline_paths.py  (imported as `Utilities.pipeline_paths`)
```

Folders described as "unfilled" above exist as placeholders for work not yet migrated in; treat
them as reserved names, not indicators that the stage is unimplemented product-wide.

**Cross-stage imports:** stage folder names start with a digit (`00_ingestion`, ...), which can't
be a dotted Python package name (`from 00_ingestion import x` is a syntax error). Instead, every
entry-point script and `conftest.py` calls `Utilities.pipeline_paths.bootstrap()`, which adds
every stage directory to `sys.path`. Modules then import each other by flat name regardless of
which stage's script is the current entry point, e.g. `02_depth_estimation/dataset.py`-adjacent
code can do `from package_loader import CameraIntrinsics` even though `package_loader.py` lives in
`00_ingestion/`. `Utilities/` itself is a real dotted package (`Utilities.worker`,
`Utilities.pipeline_paths`) since it isn't numbered.

---

## 2. Hardware Targets & Execution Environment

The backend is engineered for high-throughput local workstation compute:
- **Primary GPU Target:** AMD Radeon RX 9060 XT (16 GB VRAM, RDNA4 architecture, `gfx1200` ISA).
- **Driver & Framework:** AMD ROCm 7.1, PyTorch `2.13.0+rocm7.1`, Linux kernel 6.x.
- **Display Server Interoperability:** Because the target hardware simultaneously drives the host display server (X11/Wayland compositor), the engine enforces non-blocking compositor yields (`time.sleep(0.18)`) and isolated cache memory namespaces (`MIOPEN_USER_DB_PATH=/tmp/miopen`).

---

## 3. Ingestion & Dynamic Keyframe Filtering Engine

Raw video captures typically contain redundant stationary pauses, fast camera sweeps, and high-frequency motion blur. The ingestion engine filters the incoming frame stream to extract an optimal, continuous visual chain.

```
Raw Mobile Capture (.zip)
    │
    ▼
[ Quality Gate ] ────────► Rejects motion blur: Var(∇² I) < τ_blur
    │
    ▼
[ Pose Aligner ] ────────► Sub-ms Quaternion SLERP + Spline sync to 60 Hz VIO
    │
    ▼
[ Dynamic Selector ] ────► Depth-Adaptive Stride & Rotation Gating
    │                      + SIFT Lowe Ratio (≤ 0.75) + Epipolar RANSAC
    ▼
[ Upright Transform ] ───► Transposes 90° CW to Vertical Portrait (1080 × 1920)
    │
    ▼
[ Depth Anything 3 ] ────► Multi-View Metric Depth Estimation (DA3-Base, BFloat16 AMP)
    │
    ▼
[ Surfel Cloud Init ] ───► 2D Gaussian Surfel Initialization (Positions, Normals, Scales)
```

---

## 4. Mathematical Specifications

### 4.1 Smartphone Vertical Portrait Optics (Anisotropic Field of View)
When a smartphone is held in portrait orientation, the sensor aspect ratio ($1080 \times 1920$) produces an anisotropic field of view:
$$\text{HFOV} = 2 \arctan\left(\frac{W}{2 f_x}\right) \approx 40.8^\circ$$
$$\text{VFOV} = 2 \arctan\left(\frac{H}{2 f_y}\right) \approx 67.0^\circ$$

Because the horizontal field of view is narrow ($\text{HFOV} = 40.8^\circ$), horizontal camera panning ($\Delta\theta_{\text{yaw}}$) displaces visual features out of the frame **$\sim 1.64\times$ faster** than vertical tilting ($\Delta\theta_{\text{pitch}}$). 

To normalize rotational displacement across both axes, the engine computes the **Anisotropic Effective Rotation** $\Delta\theta_{\text{norm}}$:
$$\Delta\theta_{\text{norm}} = \sqrt{ \left(\frac{\Delta\theta_{\text{yaw}}}{\text{HFOV}}\right)^2 + \left(\frac{\Delta\theta_{\text{pitch}}}{\text{VFOV}}\right)^2 + \left(\frac{\Delta\theta_{\text{roll}}}{\text{HFOV}}\right)^2 } \times \text{HFOV}$$

---

### 4.2 Depth-Adaptive Scaling Laws
Fixed translation and rotation thresholds create severe failure modes in real scenes: small steps across large rooms produce redundant images, while standard steps near close objects cause severe parallax tearing.

#### The Parallax Disparity Principle
The pixel displacement $\Delta p$ of a 3D physical point under camera baseline translation $t_x$ is inversely proportional to metric scene depth $Z$:
$$\Delta p \approx \frac{f \cdot t_x}{Z}$$

Furthermore, the physical field-of-view span at depth $Z$ expands linearly:
$$W_{3D}(Z) = 2 \cdot Z \cdot \tan\left(\frac{\text{HFOV}}{2}\right)$$

#### The Dynamic Scaling Equations
Let $Z$ be the median metric scene depth of the current keyframe, and $Z_0 = 2.0\text{m}$ be the indoor reference depth. The allowable step parameters scale dynamically:

1. **Dynamic Maximum Translation Stride $d_{\max}(Z)$:**
   $$d_{\max}(Z) = \text{clamp}\left( d_0 \cdot \left(\frac{Z}{Z_0}\right)^{0.75}, \; d_{\min}, \; d_{\text{ceiling}} \right)$$
   - *Default parameters:* $d_0 = 1.20\text{m}$, $d_{\min} = 0.65\text{m}$, $d_{\text{ceiling}} = 1.65\text{m}$.
   - *Behavior:* In near-field areas ($Z \le 1.0\text{m}$), stride compresses to $0.65\text{m}$ to protect fine geometry; in open areas ($Z \ge 3.5\text{m}$), stride expands to $1.40\text{m}-1.65\text{m}$, eliminating redundant walking steps.

2. **Dynamic Maximum Rotation Cap $\theta_{\max}(Z)$:**
   $$\theta_{\max}(Z) = \text{clamp}\left( \theta_0 \cdot \left(\frac{Z}{Z_0}\right)^{0.50}, \; \theta_{\min}, \; \theta_{\text{absolute\_max}} \right)$$
   - *Default parameters:* $\theta_0 = 24.0^\circ$, $\theta_{\min} = 16.0^\circ$, $\theta_{\text{absolute\_max}} = 33.0^\circ$ (always strictly $< 35.0^\circ$).
   - *Behavior:* Near walls and desks, rotations are restricted to $16.0^\circ$ to prevent close-up feature shearing. In open spaces, wide panoramic sweeps up to $33.0^\circ$ are accepted.

---

### 4.3 Epipolar Geometric Verification & Lowe's Ratio Test
To prevent false-positive visual overlap on repetitive indoor textures (radiator fins, wood grain, blinds), every candidate keyframe must pass two-tier geometric verification:

1. **Lowe's Second-Nearest-Neighbor Ratio Test:**
   $$\frac{\|\mathbf{d}_i - \mathbf{d}_{j, 1}\|_2}{\|\mathbf{d}_i - \mathbf{d}_{j, 2}\|_2} < 0.75$$
   Eliminates ambiguous descriptor matches in high-dimensional SIFT space.

2. **Fundamental Matrix Epipolar Constraint:**
   $$\mathbf{x}_2^T \mathbf{F} \mathbf{x}_1 = 0$$
   Computed via RANSAC (`cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0)`). Candidate frames are rejected if verified inliers drop below $\tau_{\text{inliers}} = 8$, preventing disconnected scene islands.

---

## 5. Depth Prior Architecture: Depth Anything 3

The reconstruction engine utilizes **Depth Anything 3 Base (`depth-anything/DA3-BASE`, 0.12B
parameters)** — **not** the Giant/Large checkpoints. This is a licensing constraint, not a
quality tradeoff: DA3-Base ships under Apache 2.0 (commercially unrestricted), while DA3's
Giant/Large checkpoints are CC BY-NC (non-commercial). Using the larger model would make the
whole project commercially unusable. Never swap in a Giant/Large checkpoint without re-checking
its license first.

- **Backbone:** Vision Transformer (ViT-Base) with SwiGLU feed-forward networks.
- **Precision:** Automatic Mixed Precision (BFloat16 AMP) on ROCm with native FP32 accumulator retention.
- **Metric Scale Alignment:** Ingests metric camera intrinsics and extrinsics via `align_to_input_ext_scale=True`, enforcing physical metric consistency across sequential frames.

---

---

## 6. Scene Output Layout & Pipeline Stages

The reconstruction pipeline is organized into distinct decoupled stages under `backend/scenes/<scene_name>/`:

```
backend/scenes/<scene_name>/
├── GS_input/                           # Stage 0: Keyframes, transforms.json, depth maps & initial surfels
├── 2DGS_results/                       # Stage 1: Trained 2DGS radiance field & standard 3DGS PLY
│   ├── material_2dgs_checkpoint.pt     # - Full FP32 PyTorch checkpoint (positions, quaternions, scales, PBR)
│   ├── walkthrough_2dgs.zip            # - MLS-compliant WebGL bundle (<= 25 MB)
│   ├── <scene>_standard_3dgs.ply       # - Canonical 3DGS/2DGS PLY (SuperSplat, Antimatter15, Blender)
│   ├── training_summary.json           # - Convergence & loss statistics
│   └── stages/                         # - Intermediate checkpoints & PLY snapshots every 500 iters
├── mesh_results/                       # Stage 2: SuGaR-like watertight CAD/BIM mesh & PBR textures
│   ├── scene_architecture.glb          # - Watertight room shell + completed furniture instances
│   ├── scene_cad.dxf / scene.ifc       # - Layered CAD / BIM exchange models
│   ├── textures/*.png                  # - 2048x2048 PBR texture maps (Albedo, Normal, Roughness, Metal)
│   └── mesh_manifest.json              # - Scene graph manifest (validated by shared/schemas/)
└── floorplan_results/                  # Stage 3: Dimensioned 2D floor plan JSON & SVG
```

---

## 7. One-Command Pipeline (`run_pipeline.py`)

A compressed capture in, a trained gsplat scene and TSDF mesh out:

```bash
.venv/bin/python run_pipeline.py scenes/Bedroom3.zip
```

Work happens in a temporary `current_scene/` workspace. Pipeline steps, each also a
standalone script that can be run, inspected and resumed on its own:

| # | Step | Script | Writes |
| --- | --- | --- | --- |
| 0 | extract | `Utilities/step_extract.py` | `images/`, `00_ingestion/transforms.json` |
| 1 | panoptic2d | `05_semantic_segmentation/step_panoptic2d.py` | `scan_N/segmentation/panoptic_data/` (`npz_data/`, `overlays/`, `dinov2_image_embeddings.npy`) |
| 2 | colmap | `01_poses_refinment/step_colmap.py` | For each scan: filtered `images/` and aligned `sparse/0/`; COLMAP outputs are temporary otherwise. |
| 3 | depth | `02_depth_estimation/step_depth.py` | `depth/{depth_maps,normal_maps}/`, `depth/points3D_depth.ply`, `depth/depth_alignment.json` |
| 4 | train | `03_FastGS_DNSplatter/step_train.py` | `current_scene/scan_N/gaussian_splat/checkpoint.pt`, `current_scene/scan_N/gaussian_splat/gaussian_splat.ply` |
| 5 | mesh | `04_3DGS_to_mesh/step_mesh.py` | `<scan>/{mesh.ply,mesh.json,mesh_log.txt,mesh_stats.json}` plus sealed siblings under `<scan>/gaussian_splat/` |
| 6 | segmentation | `05_semantic_segmentation/step_segmentation.py` | `<scan>/segmentation/` (`mesh_segmented.ply`, `class_metadata.json`, `segmentation.json`, `Instances PLYs/`, `non_structural_similarity/`) |
| 7 | mesh_elaboration | `06_mesh_elaboration/run_phase06.py` | `<scan>/mesh_elaboration/{complete.ply,elements/*.ply}` |
| 8 | alignment | `07_alignment/step_alignment.py` | `multi_room_alignment/` (`scans/`, `objects/`, `stats/phase07_timing_report.json`, `stats/aligned_scans_transforms.json`) |
| 9 | floor_plans | `08_artifacts_generation/generate_floor_plans.py` | `artifacts/Generate Floor Plans/` (`generate_floor_plans_manifest.json`, floor meshes, projections, SVGs, measurements) |
| 10 | best_views | `08_artifacts_generation/extract_best_views.py` | `artifacts/Extract Best Views/` (`extract_best_views_manifest.json`, selected photo galleries) |
| 11 | pictures_360 | `08_artifacts_generation/generate_360_pictures.py` | `artifacts/Generate 360 Pictures/` (`generate_360_pictures_manifest.json`, equirectangular panoramas) |
| 12 | interactive_viewer | `08_artifacts_generation/generate_interactive_viewer.py` | `artifacts/Generate Interactive Viewer/` (`generate_interactive_viewer_manifest.json`, `tour.json`, `index.html`) |
| 13 | cinematic_flythrough | `08_artifacts_generation/generate_cinematic_flythrough.py` | `artifacts/Generate Cinematic Flythrough/` (`generate_cinematic_flythrough_manifest.json`, preview & final videos) |
| 14 | possible_views | `08_artifacts_generation/generate_possible_views.py` | `artifacts/Generate Possible Views/` (`generate_possible_views_manifest.json`, orthographic cutaway views) |

All Stages 00–08 are sequenced directly by `run_pipeline.py` (with `--from-step`, `--to-step`, `--only-step`, and `--force` support). During execution, `run_pipeline.py` incrementally writes and flushes `<workspace>/pipeline_log.txt` (combined master log), `<workspace>/pipeline_logs/<step>.log` (per-step logs), `<workspace>/pipeline_stats.json`, and `<workspace>/pipeline_summary.txt` after every step.

Most steps preserve rejected data in their own discard folders. The COLMAP step
removes unregistered or low-feature images in place and prunes the model to
match, as requested by the ingestion-result workflow. Its per-scan updates are
staged and only published after that scan succeeds. A `--force` rerun uses the
remaining images; deleted images cannot be restored by this step. Frame
basenames are never renumbered — depth maps, COLMAP image names and stats keys
are all keyed by basename.

Most steps write `<name>_log.txt` and `<name>_stats.json` alongside `pipeline_stats.json`. COLMAP keeps its detailed logs and reports in temporary storage and retains only aggregate `pipeline_stats.json` metrics; completed steps skip on re-run.

```bash
--from-step colmap      # start there, skip everything earlier
--only-step depth       # run exactly one step
--force                 # re-run; restores previously discarded frames first
                        # (frames and transforms.json only -- not a pruned sparse/0/)
--keep-workspace        # keep current_scene/ on success
```

## 8. Execution & Verification

### Running Each Phase Separately via `run_pipeline.py` (from `backend/`)

All Stages 00–08 are wired into `run_pipeline.py` and can be run individually (using `--only-step`) or as step ranges (`--from-step` / `--to-step`) against an existing workspace (`--workspace current_scene`, add `--force` to recompute a completed step):

```bash
# Phase 00 — Ingestion & extraction
.venv/bin/python run_pipeline.py --only-step extract --workspace current_scene

# Phase 05 (Part 1) — Batched 2D panoptic segmentation & DINOv2 embeddings
.venv/bin/python run_pipeline.py --only-step panoptic2d --workspace current_scene

# Phase 01 — COLMAP pose refinement & metric calibration
.venv/bin/python run_pipeline.py --only-step colmap --workspace current_scene --force

# Phase 02 — Registered-only multiview depth & dense cloud
.venv/bin/python run_pipeline.py --only-step depth --workspace current_scene

# Phase 03 — 3D Gaussian Splatting training
.venv/bin/python run_pipeline.py --only-step train --workspace current_scene

# Phase 04 — TSDF mesh extraction & sealing
.venv/bin/python run_pipeline.py --only-step mesh --workspace current_scene

# Phase 05 (Part 2) — 3D semantic projection & panoptic clustering
.venv/bin/python run_pipeline.py --only-step segmentation --workspace current_scene

# Phase 06 — Structural mesh elaboration (walls, floors, ceilings, slabs, assembly)
.venv/bin/python run_pipeline.py --only-step mesh_elaboration --workspace current_scene

# Phase 07 — Unified scan & object alignment, panels, doors, and windows
.venv/bin/python run_pipeline.py --only-step alignment --workspace current_scene

# Phase 08 — All artifact generation steps together (Steps 9–14)
.venv/bin/python run_pipeline.py --from-step floor_plans --to-step possible_views --workspace current_scene

# Phase 08 — Or each artifact macro step individually:
.venv/bin/python run_pipeline.py --only-step floor_plans --workspace current_scene
.venv/bin/python run_pipeline.py --only-step best_views --workspace current_scene
.venv/bin/python run_pipeline.py --only-step pictures_360 --workspace current_scene
.venv/bin/python run_pipeline.py --only-step interactive_viewer --workspace current_scene
.venv/bin/python run_pipeline.py --only-step cinematic_flythrough --workspace current_scene
.venv/bin/python run_pipeline.py --only-step possible_views --workspace current_scene
```

### Running Pipeline Stages Separately as Standalone Scripts (from `~/GlomeHomeTour`)

Each stage can also be executed directly as a standalone script against the active workspace:

```bash
# Stage 0: Ingestion (Quality filter, blur rejection, VIO timestamp sync)
backend/.venv/bin/python backend/00_ingestion/step_ingestion.py --workspace backend/current_scene

# Stage 1: Pose Refinement & Baseline COLMAP (Hybrid Stratified Option 1 + Strategy 1)
backend/.venv/bin/python backend/01_poses_refinment/step_colmap.py --workspace backend/current_scene --force

# Stage 2: Registered-only multiview depth, normals, and dense cloud
backend/.venv/bin/python backend/02_depth_estimation/step_depth.py --workspace backend/current_scene

# Stage 3: 3D Gaussian Splatting Training (FastGS / DNSplatter)
backend/.venv/bin/python backend/03_FastGS_DNSplatter/step_train.py --workspace backend/current_scene

# Stage 4: Mesh Extraction (3DGS to Mesh)
backend/.venv/bin/python backend/04_3DGS_to_mesh/step_mesh.py --workspace backend/current_scene

# Stage 5: 3D Semantic Segmentation
backend/.venv/bin/python backend/05_semantic_segmentation/step_segmentation.py --workspace backend/current_scene

# Stage 6: Structural Mesh Elaboration
backend/.venv/bin/python backend/06_mesh_elaboration/run_phase06.py --workspace backend/current_scene

# Stage 7: Unified Scan & Object Alignment
backend/.venv/bin/python backend/07_alignment/step_alignment.py --workspace backend/current_scene

# End-to-End Execution via Orchestrator:
backend/.venv/bin/python backend/run_pipeline.py <path_to_zip_or_dir> --workspace backend/current_scene
```

### Stage 1 (Phase 01) Architecture & Multi-Scan Optimization

Phase 01 (`step_colmap.py`) uses a **Hybrid Stratified Matching Architecture** combining:
1. **Tier-1 Fast GPU Sequential Matcher ($k=15$):** Establishes the dense temporal visual chain with zero PyTorch overhead.
2. **Tier-2 DINOv2 Semantic Loop Closures with Anchor Subsampling ($S=2$):** Queries non-local loop closures between alternating anchor frames ($S=2$) and candidates using adaptive cosine similarity thresholds ($[0.35, 0.70]$), plus **Sequential Gap Rescue** ($k=8$, $<20$ inliers) for weak tracking segments.
3. **GPU PyTorch LightGlue Matching:** Resolves deep transformer correspondence only on the stratified pairs, scaling quasi-linearly ($O(N)$).
4. **Pass 2 Targeted Exhaustive Rescue:** Any frames missed in Pass 1 mapping ($\le \max(30, 5\%\text{ of scene})$) trigger an automatic targeted exhaustive LightGlue pass to maximize registered frames.
5. **Tuned Global Bundle Adjustment:** Ratios set to `--Mapper.ba_global_frames_ratio 1.5`, `--Mapper.ba_global_points_ratio 1.5`, and `--Mapper.ba_global_max_refinements 1` (saving $>30\%$ mapping time without drift).
6. **Trajectory Outlier Filter:** Prunes coordinate explosion/glitch frames (`COLMAP_MAX_TRAJECTORY_RADIUS=15.0m`, `COLMAP_MAX_CONSECUTIVE_STEP=5.0m`).

#### Multi-Scan Lifecycle & Resource Management
- **Batched Upfront Panoptic 2D:** When processing multiple scans, `step_panoptic2d.py` executes in two batched passes across all scans: Pass 1 loads SAM 2.1 once across all scans; Pass 2 loads DINOv2 once across all scans to generate embeddings. Neural weights are never reloaded per-scan.
- **Resident GPU Matcher Cache:** PyTorch LightGlue weights remain resident in GPU VRAM across all scans in `step_colmap.py` (`_MATCHER_CACHE`) and are cleared only at stage completion.
- **Pipelined GPU/CPU Execution:** A single-worker pipeline overlaps scan $i+1$'s GPU matching and mapping with scan $i$'s CPU-bound cloud filtering and transforms publishing.
- **Granular Telemetry & Metric Ratios:**
  - Machine-readable atomic timings (`feature_extraction_s`, `sequential_matching_s`, `dinov2_pairing_s`, `lightglue_matching_s`, `pass1_mapper_s`, `pass2_rescue_matching_s`, `pass2_mapper_s`, `calibration_cleanup_s`, `total_scan_s`) and grand total time across all scans (`total_time_all_scans`) are saved into both `<scan>/pipeline_stats.json` and `<workspace>/pipeline_stats.json`.
  - Frame completeness metrics are tracked and logged: `registered_over_total` (`registered / total`) and `retained_over_registered` (`retained / registered`).

### Stage 1 & Stage 2 Registered-only Reconstruction Baseline

The production pipeline separates COLMAP registration from depth estimation and keeps both registered-only:
1. **Stage 1 (`step_colmap.py`)**: Runs image-only COLMAP, keeps all source images in `images/`, and writes the sparse model and `transforms.json` for registered images only. The registered/unregistered partition is recorded and validated; unregistered images remain available for optional recovery experiments.
2. **Stage 2 (`step_depth.py`)**: Requires a nonempty COLMAP sparse model and processes only images registered in that model. It runs DA3 multiview depth, normal estimation, alignment/cleanup, and dense registered-cloud generation. It excludes unregistered images and never fabricates or commits poses for them.

Optional post-Phase-2 recovery tools are separate from the production entry points: LightGlue+DISK can match query images to registered COLMAP tracks for sparse 2D–3D PnP, and DA3-BASE can produce pose-free window hypotheses aligned by registered anchors. Their manifests and candidate depths remain diagnostic until independent holdout validation and a separate promotion decision.

### Running gsplat training and mesh extraction

Stage 03 uses [AMD gsplat](https://github.com/AMD-Ecosystem/gsplat) with a local gfx1200 HIP patch. Build it in the backend ROCm environment, then run training and mesh extraction:

```bash
backend/03_FastGS_DNSplatter/install_gsplat_gfx1200.sh backend/.venv/bin/python
backend/.venv/bin/python backend/03_FastGS_DNSplatter/step_train.py --workspace backend/current_scene
backend/.venv/bin/python backend/04_3DGS_to_mesh/step_mesh.py --workspace backend/current_scene
```

The stage 03 checkpoint format changed to `checkpoint.pt`; old FastGS checkpoints need retraining. Phase 04 runs fusion, floater removal/SOR, mesh sealing, Gaussian infill and RGB refinement in one `mesh` invocation. It retains only `mesh.ply`, a consolidated `mesh.json`, `mesh_log.txt` and `mesh_stats.json` directly in each scan folder; no `04_3DGS_to_mesh/` output folder is created. Intermediate meshes and automatic red copies are not kept. The original `gaussian_splat/checkpoint.pt` and `gaussian_splat.ply` remain unchanged; `checkpoint_sealed.pt` and `gaussian_splat_sealed.ply` are additional complete models in the same folder. Web export and stage 06 use their explicit manifest paths. Safe retries rebuild from upstream inputs with `--only-step mesh --force`, avoiding accumulated sharpening or infill. See the [stage 04 README](04_3DGS_to_mesh/README.md) for contracts and retained artifacts.

See [stage 03 setup](03_FastGS_DNSplatter/README.md) for ROCm details and license provenance.

### Running Automated Test Suites
```bash
# Run the backend suite (pytest testpaths = backend/tests/)
backend/.venv/bin/pytest backend/tests/

# Validate shared interchange schemas
backend/.venv/bin/python3 shared/schemas/validate.py
```

### Filling selected acquisition holes

`04_3DGS_to_mesh/fill_mesh_holes.py` reports closed mesh boundary loops and can fill
small, nearly planar loops inside explicitly selected 3D boxes. Run manual
variants on an explicitly retained diagnostic raw mesh; production does not keep
unsealed copies. Coordinates are in the selected input's frame:

```bash
backend/.venv/bin/python backend/04_3DGS_to_mesh/fill_mesh_holes.py \
  --input agents_files/artifacts/mesh_holes/raw_input.ply \
  --report agents_files/artifacts/mesh_holes/boundary_loops.json
```

Inspect loop IDs, bounds, diameter, and plane deviation in the report. Define
only regions known to be continuous surfaces in a JSON list, for example:

```json
[{"name":"wall patch","min":[0,0,0],"max":[0.5,0.5,0.5],"max_diameter_m":0.15,"max_plane_deviation_m":0.02}]
```

Pass `--regions regions.json --output repaired_mesh.ply` with the same input
and report arguments to produce a separate mesh. All vertices of a loop must
lie inside one box. Open boundary chains, nonmanifold boundaries, large holes,
and nonplanar holes are left alone. This does not make the whole scene
watertight or infer missing geometry where no closed boundary exists.

For automatic filling, pass `--auto --output mesh_auto_filled.ply` instead of
`--regions`. Add `--red-output mesh_auto_filled_red.ply` for a second full mesh
with bright red patch interiors; the first output blends patch colors from the
surrounding vertices. This fills closed loops whose best fitting planar box is
at most 50 × 50 cm, plus narrow gaps up to 2 m long and 30 cm wide. Small
holes must be within 2 cm of a fitted plane; medium and narrow gaps allow up
to 10 cm. Noisy rim normals are reported but do not veto a patch. Branched
boundary junctions are split into individual cycles, while triangulation
conflicts with existing edges are resolved without adding nonmanifold edges. Patch
interiors have up to 15 mm of surface depth while their boundary edges remain
manifold. The report identifies every filled loop. Broad or nonplanar major
openings remain for inspection.

To close every detected boundary loop, including room-scale and nonplanar
openings, use `--seal-all` in place of `--auto`. Keep the result separate from
the selective repair:

```bash
backend/.venv/bin/python backend/04_3DGS_to_mesh/fill_mesh_holes.py \
  --input agents_files/artifacts/mesh_holes/raw_input.ply \
  --seal-all \
  --output agents_files/artifacts/mesh_holes/mesh_sealed.ply \
  --red-output agents_files/artifacts/mesh_holes/mesh_red.ply \
  --report agents_files/artifacts/mesh_holes/seal_all_report.json
```

The report includes the remaining boundary count. A zero count means the mesh
is closed by edge incidence; large caps can still cross unknown scene geometry
and should be inspected in the red version.
