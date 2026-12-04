# Pose Refinement and Scene Geometry

`01_poses_refinment` is backend pipeline step **1** (referred to as `colmap`; the directory keeps its historical spelling). Multi-scan workspaces process COLMAP scans serially by default (`--max-workers 1`): while the next scan executes matching and mapping on GPU/CPU, the previous scan finishes CPU calibration, sparse-cloud cleanup, and atomic staging in a background thread, keeping one LightGlue model resident across scans. `--max-workers > 1` opts into concurrent `ProcessPoolExecutor` workers synchronized on GPU via `GpuMatcherLock`.

For ARCore captures (`arcore` / `arcore_app_certified`), reconstruction runs **100% pure visual COLMAP** using SIFT/DSP-SIFT features, multi-region DINOv2 (`facebook/dinov2-small`) $O(N)$ candidate selection, native PyTorch LightGlue matching on ROCm/CUDA GPU (with OOM-safe CPU fallback), mathematical/VIO anti-aliasing verification, and multi-stage difficult-frame recovery (`colmap_recovery.py`). **No VIO/ARCore pose priors are ever fed into COLMAP mapping or Bundle Adjustment**; VIO rotations and timestamps are used strictly for tracking-chunk partitioning, candidate filtering, post-mapping orientation/step-jump guards, and post-reconstruction metric scale calibration. Images with fewer than 200 SIFT keypoints (`MIN_SIFT_FEATURES`) are pre-filtered before matching; registered models undergo a final in-memory observation cascade removing frames with fewer than 12 triangulated 3D observations (`MIN_FEATURE_PRUNE = 12`). Direct-COLMAP captures keep their supplied poses and skip feature matching.

Every source image remains in `images/` for downstream compatibility, while `registered_frames/` and `unregistered_frames/` publish hard-linked folders reflecting the final registration split. Only registered frames appear in `transforms.json` and `sparse/0/`. When ARCore metric calibration is available, metres-per-COLMAP-unit scaling is applied uniformly to sparse points and camera translations; the cloud is then voxel-deduplicated (0.01 units), statistical-outlier-filtered, wall-aligned (X/Z), and floor-shifted (`Y_min = 0.0`). `metric_scale.json` records calibration evidence (downstream steps must not re-apply it).

The production entry point is `step_colmap.py`, backed by:
- [`dinov2_retrieval.py`](file:///home/monday/Desktop/thesis/GlomeHomeTour/backend/01_poses_refinment/dinov2_retrieval.py) — 7-region DINOv2 ViT feature extractor & block-wise similarity matrix.
- [`pytorch_lightglue_matcher.py`](file:///home/monday/Desktop/thesis/GlomeHomeTour/backend/01_poses_refinment/pytorch_lightglue_matcher.py) — GPU LightGlue inference engine, 2D stratified `Distance × Similarity` pair selector, `SO(2)`/`SO(3)` mathematical anti-aliasing filters, and VIO gates.
- [`colmap_recovery.py`](file:///home/monday/Desktop/thesis/GlomeHomeTour/backend/01_poses_refinment/colmap_recovery.py) — Pass 2 DSP-SIFT augmentation, Stages 4B/4C/4D difficult-frame recovery, Sim(3) cross-checked sub-model stitching, and orientation/step-jump guards.
- [`colmap_viewer/`](file:///home/monday/Desktop/thesis/GlomeHomeTour/backend/01_poses_refinment/colmap_viewer/server.py) — Interactive FastAPI/Three.js web viewer for sparse point clouds, camera frustums, registered/unregistered status, and 2D feature tracks.

## Pipeline flow

```text
each ingestion_results.json + relative image/pose/model paths
                    │
                    ├── source_format: arcore / arcore_app_certified
                    │     1. GPU SIFT extraction + <200-keypoint prefilter
                    │     2. Chunk partitioning (time gap > 6s, step > 1m, VIO relocalization snap)
                    │     3. Tier-1 Native GPU Sequential Matcher (k = 15)
                    │     4. Tier-2 Multi-Region DINOv2 (7 regions) -> 2D Stratified Pairs
                    │        + Sequential Gap Rescue + Chunk Boundary Bridges
                    │     5. GPU LightGlue (batch=1, <=768 MB VRAM cache) -> colmap geometric_verifier
                    │        -> VIO Rotation Gate & SO(2) Cross-Chunk Yaw + SO(3) Cycle Filter
                    │     6. Pass 1 COLMAP Mapper (seeded + auto multi-model collapse recovery)
                    │        -> VIO-snap-aware Orientation Prune
                    │     7. Pass 2 Bounded O(|U|) Rescue (top max_rescue_frames by bridge weight):
                    │        - Per-frame DSP-SIFT (multi-scale root-SIFT) on difficult frames
                    │        - Temporal (k=10) + DINOv2 top-25 stratified + 2-hop pairs -> LightGlue
                    │        - Pass 2 Mapper (+ BA) -> Orientation Prune
                    │     8. Stages 4B/4C/4D Recovery (colmap_recovery.py):
                    │        - Stage 4B: Intra-component LightGlue + Overlap Sub-model Sim(3) Stitching
                    │          (post-build bridge attachment & 3D-3D Sim(3) fallback)
                    │        - Stage 4C: Low-obs recycle (<12) + Neighbor boost + Pre-tri + image_registrator
                    │        - Follow-up Stage 4B pass (post-4C) if new bridges unlocked clusters
                    │        - Stage 4D: VIO- & step-gated OpenCV RANSAC PnP + Triangulation + BA
                    │
                    └── source_format: colmap
                          load supplied model -> feature-count filter
                    │
                    ▼
          Final In-Memory Observation Cascade (<12 3D obs) & Pre-Calib Orientation Prune
          ARCore Metric Scale Calibration -> Clean Point Cloud -> Rigid Wall/Floor Alignment
          Post-Transform Outlier Prune (radius, detached, ARCore-aware hairpin, gravity, vertical jump)
          ├── sparse/0/ contains registered cameras and sparse 3D point cloud
          ├── transforms.json contains only registered camera poses & intrinsics
          ├── registered_frames/ & unregistered_frames/ (parallel hard-links)
          ├── frame_matches/ retains verified pair evidence for every source image
          └── pipeline_stats.json records stage_timings, substep_timings & ratios
```

### Inputs and outputs

Each scan is selected from its `ingestion_results.json`; paths are relative to that scan. For ARCore captures, COLMAP initializes its shared camera from the recorded intrinsics (averaging focal lengths for `SIMPLE_PINHOLE`) and refines its focal length during reconstruction. SIFT features are matched by LightGlue by default. The default `--matcher exhaustive` tests every image pair. `--matcher spatial` remains available for sequential matching plus camera-position-based spatial matching; `--matcher sequential` uses only the temporal window. ARCore positions select candidate pairs only in spatial mode; poses and position priors are not passed to the mapper or bundle adjustment. `COLMAP_FEATURE_MATCHING_TYPE` and `COLMAP_FEATURE_MATCHING_USE_GPU` can override the feature matcher and its device for controlled runs. `images/` retains every input image for existing downstream steps; `registered_frames/` and `unregistered_frames/` provide separate hard-linked folders for the final registration split. The existing `transforms.json` supplies frame names, timestamps, and optional compass readings, then is rewritten with final COLMAP poses and intrinsics. The continuous `trajectory.csv` is retained as source capture metadata and is not transformed or used as a pose source. For direct COLMAP input, the supplied sparse model is filtered without remapping.

The matcher configuration is included in the Phase 1 input signature. Existing outputs from the previous matcher configuration are marked stale and will be rebuilt the next time Phase 1 runs.

#### Hybrid $O(N)$ Matching, Anti-Aliasing Verification & Difficult-Frame Recovery

For captures with $>50$ images (when `COLMAP_FORCE_EXHAUSTIVE != 1`), Phase 01 replaces $O(N^2)$ exhaustive matching with a multi-stage $O(N)$ architecture:

1. **Tracking Chunk Partitioning (`compute_frame_chunks`):** Splits ordered frames into continuous VIO tracking chunks across pauses ($\Delta t > 6.0\,\text{s}$), coordinate jumps ($\Delta d > 1.0\,\text{m}$), or VIO relocalization snaps ($\Delta t \ge 2.5\,\text{s} \land \Delta R \ge 50^\circ$, $\Delta R \ge 32^\circ \land \Delta d \ge 0.45\,\text{m}$, or $\Delta R \ge 45^\circ \land \Delta d \ge 0.35\,\text{m}$) while preserving smooth in-place turns.
2. **Tier-1 Native GPU Sequential Matcher ($k=15$):** Fast GPU brute-force matching across neighboring temporal frames.
3. **Multi-Region DINOv2 & 2D Stratified Loop Closures (`dinov2_retrieval.py` + `select_stratified_neighbors`):** Extracts 7 spatial embeddings per image (`[CLS]`, top/bottom halves, 2×2 quadrants) via `facebook/dinov2-small` so frames with partial corner/ceiling overlap still surface as candidates. Candidate peers are selected in a **2D grid of `(DistanceBand × SimilarityTier)`** (`near`/`mid`/`far` × `>=0.80`, `[0.65,0.80)`, `[0.50,0.65)`, `[min,0.50)`) with **Temporal NMS** (`min_temporal_sep=2`) so quotas are never exhausted by 10 redundant frames 10 cm apart.
4. **VIO Optical-Axis & Dual Geometric Verification (`run_pytorch_lightglue_matcher`):**
   - Pre-filters same-chunk non-local DINOv2 candidates by VIO optical-axis angle ($\theta \le 65^\circ$) and supplements weak sequential segments (`find_sequential_gaps`, $<20$ inliers within $k=5$) and chunk boundaries (`find_chunk_boundary_pairs`, $\pm 5$ frames).
   - Evaluates LightGlue on ROCm/CUDA GPU at `batch_size=1` with `mp=True` and bounded VRAM pre-staging ($\le 768\text{ MB}$, auto-falling back to streaming / CPU on `torch.cuda.OutOfMemoryError`).
   - Decomposes verified `E` matrices via `cv2.recoverPose` (`filter_verified_matches_by_vio`) to reject gravity/rotation outliers ($\Delta \theta > 30^\circ$, with chunk-gated sequential exemption and boundary-bridge preservation; calibrated `config=2` same-chunk pairs enforce strict $\le 30^\circ$ rotation agreement without high-inlier relaxation).
   - Runs **1D circular RANSAC over Cross-Chunk $\text{SO}(2)$ Yaw Offsets** and **Visual $\text{SO}(3)$ Triplet Cycle Consistency** ($\le 22^\circ$, `filter_matches_by_cycle_and_chunk_consensus`), eliminating $90^\circ$/$180^\circ$ repetitive-wall folds before mapping.
5. **Pass 1 Mapping + Collapse Recovery + Bounded $O(|U|)$ Pass 2 Rescue (`step_colmap.py`):**
   - Pass 1 runs COLMAP mapper with deterministic seeding (`--Mapper.random_seed`, `COLMAP_MAPPER_RANDOM_SEED=0`, `abs_pose_min_num_inliers=18`, `ba_global_frames_ratio=1.5`, `ba_global_points_ratio=1.5`, `ba_global_max_refinements=1`). If Pass 1 collapses (`< max(10, 45%)` frames while `_largest_verified_component_size` is $\ge 2\times$ larger), it purges conflicting edges touching collapsed outliers and runs automatic multi-model retries (`retry1`/`retry2`). It then prunes any gravity-flipped or chunk-yaw-folded Pass 1 outliers + conflicting database edges so they re-enter Pass 2 cleanly.
   - Pass 2 always runs whenever unregistered frames exist (no skip cliff when $|U| > \text{max\_rescue\_frames}$), ranking unregistered frames by verified bridge weight to bound DSP-SIFT (`augment_difficult_frames_sift`) and LightGlue candidate matching (`max_keypoints=4096`, temporal $k=10$ + DINOv2 top-25 stratified + 2-hop transitive pairs) to `max(60, 30% of scene)` while letting Pass 2 mapper (`abs_pose_min_num_inliers=12`, `min_inlier_ratio=0.20`, `max_reg_trials=15`) + global BA and Stages 4B/4C/4D recover the full unregistered set.
6. **Stages 4B / 4C / 4D Difficult-Frame Recovery (`colmap_recovery.py`):**
   - **VIO-Snap Disambiguation (`find_orientation_outlier_frames`):** Splits chunks into sub-consensus segments at ARCore VIO relocalization snaps (smooth COLMAP rotation $\Delta R_{\text{col}} \le 25^\circ$ across a large ARCore snap $\Delta R_{\text{arc}} \ge 30^\circ$ and $\Delta R_{\text{arc}} - \Delta R_{\text{col}} \ge 20^\circ$) so valid COLMAP frames are not falsely pruned as `"yaw_fold"`.
   - **Stage 4B:** Runs dense intra-component LightGlue on small disconnected components ($2 \le |C| \le 30$) including top-6 bridges (`r >= 15`), maps local overlap-included sub-models (`top_bridges[:8]`, `abs_pose_min_inlier_ratio=0.06`, `max_reg_trials=10`), attaches missing bridges post-build via `_attach_bridges_to_submodel` when `< 2` bridges registered, computes dual-verified $\text{Sim}(3)$ (with `compute_submodel_to_main_sim3_from_3d_corrs` 3D-3D correspondence RANSAC fallback when `shared=0`), triangulates into the main model, and fast-rejects any merge violating validated chunk yaw consensus or step-length bounds.
   - **Stage 4C + Follow-Up 4B:** Recycles isolated low-observation registered frames ($<12$ 3D obs), boosts triangulation among registered border peers ($\le 150$ pairs), runs full-model `point_triangulator`, and iterates `colmap image_registrator` + BA. If Stage 4C newly bridges an unregistered cluster ($\ge 2$ frames), a follow-up Stage 4B stitch round runs immediately.
   - **Stage 4D:** Runs strictly VIO-gravity-, chunk-yaw-, and metric-step-gated OpenCV `solvePnPRansac` on remaining singletons, triangulates, and bundle adjusts (`--BundleAdjustmentCeres.max_num_iterations`).

Full brute-force exhaustive pairing remains available via `--force-exhaustive` (or `COLMAP_FORCE_EXHAUSTIVE=1`).

#### OOM Safeguards & Memory Lifecycle

Phase 01 explicitly bounds both host RAM and GPU VRAM across stages so large scans or multi-scan workspaces never hit OOM:
- **DINOv2 (`dinov2_retrieval.py`):** Caches float16 embeddings (~5 KB/frame); extracts under `torch.inference_mode()` + float16 autocast with automatic batch-size halving (`32 -> 16 -> 8 -> 4 -> 1`) on `torch.cuda.OutOfMemoryError` and CPU fallback at batch=1; unloads model weights & empties CUDA cache in `finally`; computes sub-region dot products in row blocks (`block_size=256`).
- **LightGlue (`pytorch_lightglue_matcher.py`):** Caps keypoints per image to `COLMAP_LIGHTGLUE_MAX_KEYPOINTS=2048` (Pass 1) / `4096` (Pass 2) by scale, runs `batch_size=1` to avoid LightGlue dynamic width-pruning ROCm attention spikes (>5.4 GiB), limits VRAM pre-staging via `COLMAP_LIGHTGLUE_VRAM_CACHE_MB=768` with automatic fallback to per-pair CPU→GPU streaming on OOM, releases host tensor caches before spawning `colmap geometric_verifier`, and stores compact `(N, 2)` XY slices in VIO/cycle filters.
- **Process/Model Cleanup:** `step_colmap.py` keeps `_MATCHER_CACHE` resident across serial scans under `GpuMatcherLock` and clears it at process exit (`clear_lightglue_matcher_cache()`).

#### Atomic Telemetry & Verified Benchmarks

Every scan records both coarse stage totals (`stage_timings`) and fine-grained per-substep timings (`substep_timings`, covering SIFT extraction/prefilter, Tier-1 sequential, DINOv2 embeddings & pairing, Tier-2 LightGlue DB load/pre-stage/inference/geometric verification/VIO & cycle filters, Pass 1/Pass 2 mapper/BA/pruning, Stage 4B/4C/4D recovery substeps, calibration/cloud alignment, and atomic commit) into `<scan>/pipeline_stats.json` and `<workspace>/pipeline_stats.json`.

Verified end-to-end benchmarks (`step_colmap.py` before pure-logging refactor):
- **`scan_1` (222 frames, difficult room/ceiling transitions):** `221/222 (99.5%)` registered, `220/221 (99.5%)` retained (`99.1%` total), `0` orientation outliers, max intra-chunk yaw spread $\le 16.62^\circ$, `34,801` 3D points, `points3D.ply Y_min = 0.000000 m`, total elapsed **`259.50s` (`4.33 min`)**.
- **`scan_5` (168 frames, repetitive bathroom tiles — prior 180° wall fold stress case):** `167/168 (99.4%)` registered, `167/167 (100.0%)` retained, `0` orientation outliers, chunk yaw spreads $4.50^\circ$ & $6.83^\circ$ (zero wall fold), `25,346` 3D points, `points3D.ply Y_min = 0.000000 m`, total elapsed **`109.18s` (`1.82 min`)**.

Verified post-hardening targeted rerun on `current_scene` (`--scans scan_1 scan_2 scan_6 --force`, wall-clock **`648.2s` / `10.80 min`** with overlapped CPU finalization):
- **`scan_1` (222 frames):** `218/222 (98.2%)` registered, `216/218 (99.1%)` retained (`97.3%` total), metric scale `0.22849 m/unit`, elapsed **`300.83s` (`5.01 min`)**.
- **`scan_2` (171 frames):** `170/171 (99.4%)` registered, `170/170 (100.0%)` retained, metric scale `0.18492 m/unit`, elapsed **`177.56s` (`2.96 min`)**.
- **`scan_6` (160 frames):** `157/160 (98.1%)` registered, `157/157 (100.0%)` retained (`100%` of frames passing the 200-kpt SIFT prefilter), metric scale `0.24302 m/unit`, elapsed **`192.87s` (`3.21 min`)**.

#### Key Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `COLMAP_FORCE_EXHAUSTIVE` | `0` | Force $O(N^2)$ exhaustive LightGlue matching even when $N > 50$. |
| `COLMAP_HYBRID_STRATEGY` | `gap_rescue` | Hybrid pairing policy (`gap_rescue`, `guaranteed_k3`, `guaranteed_k5`). |
| `COLMAP_MAPPER_RANDOM_SEED` | `0` | Deterministic random seed passed to COLMAP Pass 1 and Pass 2 mappers. |
| `COLMAP_SEQUENTIAL_OVERLAP` | `15` | Tier-1 GPU sequential matcher window size. |
| `COLMAP_DINOV2_BATCH_SIZE` | `32` | Initial DINOv2 GPU inference batch size (auto-halved on OOM). |
| `COLMAP_LIGHTGLUE_MAX_KEYPOINTS` | `2048` | Tier-2 keypoint cap per image sorted by affine scale. |
| `COLMAP_LIGHTGLUE_RESCUE_MAX_KEYPOINTS` | `4096` | Pass 2 difficult-frame keypoint cap (includes DSP-SIFT keypoints). |
| `COLMAP_LIGHTGLUE_VRAM_CACHE_MB` | `768` | Maximum VRAM budget for pre-staging active image tensors during LightGlue matching. |
| `COLMAP_DINO_MAX_VIO_ANGLE_DEG` | `65.0` | Maximum VIO optical-axis angle for same-chunk non-local candidates & VIO gate. |
| `COLMAP_MAX_ROT_DISCREPANCY_DEG` | `30.0` | Maximum allowed relative rotation discrepancy vs VIO in `filter_verified_matches_by_vio`. |
| `COLMAP_MAX_GRAVITY_ERROR_DEG` | `25.0` | Post-mapping gravity tilt outlier threshold. |
| `COLMAP_MAX_YAW_FOLD_DEG` | `35.0` | Intra-chunk consensus yaw fold outlier threshold. |
| `COLMAP_ENABLE_RESCUE` | `1` | Enable Pass 2 $O(\|U\|)$ DSP-SIFT + LightGlue rescue. |
| `COLMAP_ENABLE_SUBMODEL_RECOVERY` | `1` | Enable `colmap_recovery.py` Stages 4B/4C/4D difficult-frame recovery. |

The step writes or updates:

| Path | Contents |
| --- | --- |
| `<scan>/images/` | Every source image, retained for downstream compatibility and post-Phase-2 recovery. |
| `<scan>/registered_frames/` | Hard-linked source images present in the final filtered COLMAP model. |
| `<scan>/unregistered_frames/` | Hard-linked source images absent from the final filtered model, including SIFT-prefiltered images. Empty when all source images register. |
| `<scan>/frame_matches/` | `index.json` maps every source image to a per-frame JSON record listing tentative and geometrically verified match peers and counts, including unregistered images. For image-only COLMAP, `colmap_matches.db` retains keypoints, tentative match rows, and verified feature-index correspondences. A SIFT-prefiltered frame records its rejection reason; direct-COLMAP input records that it has no feature database. |
| `<scan>/sparse/0/{cameras,images,points3D}.{txt,bin}` | Filtered COLMAP model, with points and camera poses transformed into the final aligned world frame. |
| `<scan>/sparse/0/points3D.ply` | Voxel-deduplicated and statistical-outlier-filtered initialization cloud, transformed with the sparse model. |
| `<scan>/metric_scale.json` | Early ARCore/COLMAP step-length calibration, rejected-transition evidence, scale-application status, and output units. This is an audit report; the factor is already applied to the sparse model and poses when calibration is available. |
| `<scan>/transforms.json` | For ARCore-origin captures, frame timestamps plus camera-to-world poses and intrinsics generated from the final COLMAP model. |
| `<scan>/trajectory.csv` | Original ARCore capture trajectory, retained unchanged as metadata; it does not align with the image-only COLMAP world. |
| `<scan>/camera_trajectory.obj` | 3D Wavefront OBJ containing the reconstructed camera path polyline (`Camera_Trajectory`) and wireframe pyramids (`Camera_Frustums`) with orientation indicators. |
| `<scan>/scan_1_cameras.blend` | Self-contained Blender scene with 3D trajectory tube, wireframe frustums, sparse colored point cloud, individual camera objects, and an animated first-person tour playback camera. |
| `<scan>/import_cameras_into_blender.py` | Standalone Python script to import and set up the camera trajectory, frustums, and point cloud inside Blender 4.x. |
| `<scan>/ingestion_results.json` | Updated to `poses_format: colmap` and point `colmap_model_path` to `sparse/0` after this stage succeeds. `source_format` still records how ingestion received the capture. |
| `<scan>/colmap_stage_manifest.json` | Stage version, input-content signature, output model identity, and exact registered/unregistered image partition; used to detect stale or incomplete Phase-1 outputs before skipping a rerun. |

After editing text poses, the stage removes old binary and rig/frame records before
rebuilding the binary model. COLMAP infers fresh per-image frames from the final
image poses; stale `frames.txt` would otherwise override `images.txt`.

COLMAP reports and intermediate models stay in scratch storage. The image-only path retains its compact recovery match output under `frame_matches/`; the copied database is required when recovery needs the actual feature-index correspondence arrays. The registered/unregistered image folders use hard links created concurrently via `ThreadPoolExecutor` to avoid duplicating image storage. On ARCore-origin scans, images with fewer than 200 extracted SIFT keypoints are removed from the feature database before matching, saving matching and mapping work; this does not save feature-extraction time. The prefilter is not applied to direct-COLMAP scans, which skip SIFT extraction. Both routes then remove frames with fewer than 12 triangulated 3D observations (`MIN_FEATURE_PRUNE = 12`). Rather than iteratively shelling out to COLMAP `image_deleter` and `model_converter`, the stage computes the full observation track pruning cascade in memory and executes a single model pruning pass. Monocular COLMAP starts with arbitrary scale; wall alignment and moving minimum Y to zero only set orientation and origin. A validated ARCore calibration converts the output to metres; direct-COLMAP inputs remain in arbitrary units. When it replaces a model, the stage clears downstream `depth`, `train`, and `mesh` completion records so the pipeline recomputes them, while leaving their existing artifacts on disk. By default scans are processed serially for COLMAP (`--max-workers 1`) while the previous scan's CPU cleanup and publication overlap the next scan's matching and mapping. Higher `--max-workers` values opt into concurrent `ProcessPoolExecutor` workers with separate process-local LightGlue caches.

## Coordinate and processing notes

For ARCore-origin captures, COLMAP initializes a shared `SIMPLE_PINHOLE` camera from the recorded intrinsics and estimates its focal length and camera poses from the ordered images. Direct-COLMAP input skips feature extraction, matching, and pose refinement; it only filters the supplied model by tracked 3D observations.

After image filtering, ARCore-origin scans estimate metres per COLMAP unit from corresponding early ARCore and COLMAP camera-center motion. Large adjacent-step disagreements are rejected and split the trajectory; the estimate then uses within-segment baselines to avoid carrying a detected local drift into scale calibration. The report records the accepted and rejected steps, robust estimate and consistency statistics. When the estimate is available, the factor is applied uniformly to every sparse 3D point and camera translation before cloud cleanup and axis alignment; the regenerated binary/text model, PLY and `transforms.json` therefore contain metric coordinates. The depth phase consumes those coordinates as-is and must not apply the recorded factor again. Direct-COLMAP scans have no ARCore scale reference and remain in arbitrary COLMAP units. This metric estimate is grounded in ARCore motion, not an independent surveyed room dimension.

The cleaned cloud uses 0.01-coordinate-unit voxel deduplication (one centimetre when metric calibration is available) and statistical outlier removal. The final rigid transform rotates the cloud so its dominant horizontal edges follow X/Z, then translates it so the cleaned cloud's minimum Y is zero. It is applied to every COLMAP point and camera pose. For ARCore-origin input, `transforms.json` is regenerated from those aligned poses using the mapper's shared `SIMPLE_PINHOLE` camera calibration.

Both routes estimate up from the consensus camera-up direction and fail if camera orientations are too inconsistent. This step does not emit scene dimensions, floor charts, or visual diagnostics. Multi-scan iteration is implemented here; later pipeline steps still expect a single scene at the workspace root.

## Module and function reference

### Production path and COLMAP conversion

#### `step_colmap.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `discover_scenes(workspace)` | Workspace → ordered `(scene_dir, ingestion_results.json)` pairs; supports root-single-scan and `scan_N/` layouts. |
| `resolve_result_path(scene_dir, value, field, required=False)` | Scan dir and result-relative path → validated path contained within the scan, or `None`. |
| `load_ingestion_result(result_path)` | Result manifest → validates the supported format and resolves its image, transform, or COLMAP-model paths. |
| `count_registered_features(sparse_dir)` | Text COLMAP model → `{image_basename: tracked_3d_observation_count}`. This counts triangulated tracks, not untriangulated SIFT detections. |
| `_largest_verified_component_size(database, min_rows=15)` | COLMAP feature database → size of the largest connected component in `two_view_geometries` (`rows >= min_rows`), used to detect catastrophic Pass-1 mapper collapse. |
| `scale_colmap_model(sparse_dir, scale)` | Text COLMAP model and metres-per-unit factor → multiplies point coordinates and camera translations uniformly, leaving rotations unchanged. |
| `_run_colmap(command)` | COLMAP argument list → runs the executable with the backend subprocess environment and raises on failure. |
| `discard_low_sift_images(database)` | COLMAP feature database → removes images and their extracted features when fewer than 200 keypoints were detected; returns rejected basenames before matching. |
| `run_image_only_colmap(images_dir, files, work_dir, matcher, frame_positions=None, frame_rotations=None, camera_params=None, num_threads=None, stage_timings=None, frame_chunk_ids=None, substep_timings=None)` / `write_model_text(model_path, output_path)` | RGB images, ordered image list, scratch path, pair-search policy, VIO orientation metadata, and thread limits → extracts GPU SIFT features, applies `<200`-kpt prefilter, runs Tier-1 sequential + Tier-2 multi-region DINOv2 + GPU LightGlue + VIO/cycle filters + seeded Pass 1 mapper (with automatic multi-model collapse recovery) + bounded Pass 2 rescue + Stages 4B/4C/4D recovery without pose priors, logging exact atomic substep timings. |
| `merge_colmap_models(model_dirs, work_dir, min_common_images=3)` | Discovered sub-model paths, scratch directory, and common image threshold → iteratively pairs and merges sub-models sharing $\ge 3$ registered frames via `colmap model_merger` (computing 7-DoF Sim(3) absolute orientation), then runs `colmap bundle_adjuster` to jointly optimize multi-room reconstruction continuity. |
| `compute_pruned_frames_cascade(sparse_dir, keep, min_obs=MIN_FEATURE_PRUNE)` | Sparse model and kept image names → simulates COLMAP 3D track degradation in memory to find all frames dropping below `min_obs` (`12` by default) without running repeated subprocesses. |
| `prune_model(sparse_dir, names)` | Sparse model and dropped basenames → removes image observations/tracks with COLMAP `image_deleter`. |
| `prune_low_feature_frames(sparse_dir, keep)` | Sparse model and mutable kept-image set → uses in-memory track cascade to delete all frames falling below `MIN_FEATURE_PRUNE` (12) registered 3D observations in a single pass; returns removed basenames. |
| `clean_point_cloud(sparse_dir)` | Filtered model → writes and returns voxel-deduplicated, statistical-outlier-filtered XYZ/RGB arrays. |
| `_rotation_to_up(up)`, `_alignment_transform(xyz, sparse_dir)`, `transform_colmap_model(...)`, `write_colmap_transforms(...)` | Up vector / cleaned cloud and model / model and frame timestamp metadata → builds the rigid transform, applies it to sparse points and camera poses, then writes an aligned transforms manifest from COLMAP. |
| `_image_files(images_dir)`, `_stage_images(...)`, `_commit_scene(...)` | Image folder and inputs → pre-creates parent directories and stages images in parallel (`ThreadPoolExecutor`), then atomically publishes outputs with the sparse model, pose files, and registration manifest. |
| `_remove_legacy_outputs(scene_dir)` | Scan folder → removes prior stage/debug outputs left by the older layout. |
| `_process_scene_worker(scene_dir, result_path, scratch_root, matcher, mapper_threads)` | Scan directory, manifests, and mapper threads → picklable worker executing full pipeline for one scan with buffered logging. |
| `process_scene(scene_dir, result_path, scratch_root, matcher, ctx)` | One scan and its ingestion result → runs image-only COLMAP for ARCore-origin images or filters an existing COLMAP model, then aligns and publishes outputs. |
| `_invalidate_downstream_stats(workspace, scene_dirs)` | Workspace and changed scans → removes stale depth/training/mesh completion records without deleting their files. |
| `main(argv=None)` | `--workspace`, `--matcher`, `--force`, `--max-workers`, `--scans` → runs Phase 1 (optionally scoped to specific `scan_N` folders while preserving existing `pipeline_stats.json` entries for untouched scans), serially by default or concurrently when `--max-workers > 1`, publishes the COLMAP sparse model and separate registered/unregistered image folders, and records aggregate pipeline stats. |

#### `dinov2_retrieval.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `pool_dinov2_tokens_to_regions(last_hidden_state)` | ViT patch tokens `(B, 1+H*W, D)` → L2-normalized `(B, 7, D)` tensor (`[CLS]`, top/bottom halves, 2×2 quadrants) for partial-overlap frame retrieval. |
| `compute_multiregion_similarity(embeddings, block_size=256)` | `(N, 7, D)` embeddings → `N×N` similarity matrix `max(S_glob, 0.85 * S_reg_max + 0.15 * S_glob)` computed in row blocks to bound peak RAM. |
| `ensure_dinov2_region_embeddings(scene_dir, image_files, batch_size=32, timings_out=None)` | Scan dir & ordered images → loads or extracts float16 cached `(N, 7, 384)` embeddings under `inference_mode()` + autocast with OOM batch-size halving (`32->16->8->4->1`) and explicit VRAM teardown. |

#### `pytorch_lightglue_matcher.py`

| Function / Class | Inputs → outputs and behavior |
| --- | --- |
| `GpuMatcherLock(lock_file)` | Context manager using `fcntl.flock` on `/tmp/glome_gpu_matching.lock` to serialize GPU matching across processes, preventing multi-process VRAM OOM. |
| `get_lightglue_matcher(...)` / `clear_lightglue_matcher_cache()` | Cached resident LightGlue model in `_MATCHER_CACHE` (`batch_size=1`, `mp=True`) and explicit teardown helper called after final scan cleanup. |
| `select_stratified_neighbors(...)` | Similarity row & distance bands → picks up to `target_max_images` candidates evenly distributed across `(DistanceBand × SimilarityTier)` cells with Temporal NMS (`min_temporal_sep`). |
| `generate_dinov2_candidate_pairs(...)` | Multi-region embeddings, chunk IDs, VIO rotations → generates candidate pairs via 2D stratified selection + VIO optical-axis pre-gate (`<= 65°` same-chunk). |
| `run_pytorch_lightglue_matcher(..., timings_out=None)` | COLMAP DB & candidate pairs → pre-stages up to 768 MB VRAM (falling back cleanly to per-pair streaming or CPU on OOM), runs LightGlue, frees host tensors, runs `colmap geometric_verifier`, VIO rotation filter, and cycle/chunk filter while recording exact atomic timings. |
| `ColmapDatabaseData` | Database path & keypoint ceiling → loads top-K scale-ranked keypoints and L2-normalized descriptors into CPU host memory and releases raw SQLite blobs immediately. |
| `compute_frame_chunks(...)` | Ordered frames, timestamps, ARCore positions & rotations → splits continuous tracking chunks across pauses (`> 6s`), position jumps (`> 1m`), and VIO relocalization snaps (`dR >= 32° & dp >= 0.45m`, `dR >= 45° & dp >= 0.35m`, or `dt >= 2.5s & dR >= 50°`). |
| `filter_verified_matches_by_vio(...)` | Verified pairs & VIO rotations → decomposes `E` via `cv2.recoverPose`; purges gravity/rotation outliers (`> 30°`, strictly enforced on calibrated `config=2` same-chunk pairs) with chunk-gated sequential exemption & boundary bridges (`>= 10` inliers within `k <= 8`). |
| `filter_matches_by_cycle_and_chunk_consensus(...)` | Verified pairs, chunk IDs, optional Pass-1 poses → prunes perceptually aliased edges failing 1D circular RANSAC cross-chunk $\text{SO}(2)$ yaw consensus or $\text{SO}(3)$ visual triplet cycle consistency (`> 22°`). |
| `find_sequential_gaps(...)` / `find_chunk_boundary_pairs(...)` / `find_two_hop_expansion_pairs(...)` | COLMAP DB graph helpers identifying weak temporal links (`< 20` inliers), chunk boundary neighborhoods, and $O(\|U\|)$ 2-hop transitive bridge candidates. |

#### `colmap_recovery.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `find_orientation_outlier_frames(...)` / `purge_outlier_db_edges(...)` | COLMAP model & VIO rotations → splits chunks at ARCore VIO relocalization snaps (smooth COLMAP rotation + large ARCore jump), detects genuine gravity-tilted (`> 25°`) or intra-chunk yaw-folded (`> 35°`) frames, and deletes conflicting database edges before re-mapping. |
| `augment_difficult_frames_sift(...)` | Database, images, unregistered names → extracts per-image Domain-Size Pooled SIFT (`estimate_affine_shape=1`, `domain_size_pooling=1`, `first_octave=-1`) solely for difficult frames and upgrades keypoint tables in place. |
| `solve_umeyama_sim3(...)` / `compute_submodel_to_main_sim3(...)` / `compute_submodel_to_main_sim3_from_3d_corrs(...)` | Shared registered cameras, 3D point correspondences, & ARCore geometry → solves 7-DoF Sim(3) (with internal step-scale, chord, visual depth scale, and 3D-3D correspondence RANSAC fallbacks) to align local overlap sub-models to the main model. |
| `_attach_bridges_to_submodel(...)` / `_run_stage4b_stitch_rounds(...)` | Completed sub-model & verified graph → attaches missing registered bridges via `point_triangulator` + relaxed `image_registrator` when `< 2` bridges registered, and iterates Sim(3) stitching rounds. |
| `recover_unregistered_submodels(..., timings_out=None)` | Main binary model, DB, VIO metadata → orchestrates Stage 4B (intra-component LightGlue + overlap sub-model Sim(3) stitching + global BA), Stage 4C (low-obs recycle + neighbor boost + pre-triangulation + `image_registrator`), follow-up Stage 4B stitch round if Stage 4C unlocks new bridges, and Stage 4D (VIO/step-gated OpenCV RANSAC PnP + triangulation + BA) with atomic per-substep timings. |

#### `colmap_viewer/` (Interactive Quality Assessment Tool)

Web-based 3D & 2D interactive COLMAP diagnostic viewer (`server.py`, `data_loader.py`, `index.html`, `viewer.js`, `style.css`). Launches on `http://127.0.0.1:8765` to inspect registered vs. unregistered frames (clickable/keyboard-navigable list), highlighted 3D feature observations for the selected camera cone (blue = active, green/red = neighboring registered/unregistered cones up to next registered neighbor in each direction), and auto-reloads on `sparse/0/` or `colmap_stage_manifest.json` updates (`mtime_ns`).

```bash
.venv/bin/python -m colmap_viewer.server --workspace current_scene --scan scan_1 --port 8765
```

#### `convert_transforms_to_colmap.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `run(cmd)` | Argument-list command → runs a COLMAP subprocess and fails on nonzero exit. |
| `group_by_zoom(transforms, rel_tol=0.01)` / `_within(value, ref, rel_tol)` | Transform manifest → contiguous frame groups with approximately equal focal lengths, using relative tolerance; helper tests focal similarity. |
| `stage_zoom_groups(source_path, images_path, groups)` | Source, image root and groups → stages per-camera image folders (links where possible) for `single_camera_per_folder`. |
| `build_manual_model(groups, distortion, db_path, manual_dir)` | Zoom groups, distortion parameters, COLMAP DB and target dir → writes the initial sparse model from known ARCore poses and camera intrinsics. |
| `write_pose_priors(groups, db_path, sigma_m)` | Groups, COLMAP DB and positional sigma → writes camera-center priors into COLMAP’s pose-prior tables. |
| `run_bundle_adjustment(mode, db_path, images_path, input_dir, output_dir, sigma_m)` | Mode (`pose_prior`, `unconstrained`, `none`), DB, image/model paths and sigma → selects the configured BA route and writes the resulting model. |
| `to_txt(model_dir)` | Binary model directory → produces/updates its COLMAP text representation. |
| `hold_rotations_at_init(refined_dir, manual_dir, flagged, out_dir)` | Refined and initial models, flagged image names and output dir → restores selected initial rotations while retaining other refined poses. |
| `triangulate(db_path, images_path, input_dir, output_dir)` | Database, images and input/output model dirs → runs fixed-pose point triangulation. |
| `main()` | CLI options include source, matcher, BA mode/prior, feature and spatial matching limits, diagnostics, keyframe export and database retention → orchestrates the older ARCore-seeded conversion utility. It is not called by the production step. |

### Scene extent and floor diagnostics

These diagnostics now live in `02_depth_estimation/` and read that stage's
`depth/points3D_depth.ply` and `depth/poses_da3.npz`. See its README for the
commands and outputs. The wall-orientation primitive remains shared in
`Utilities/scene_alignment.py` because this stage uses it to axis-align the
COLMAP model.

### Keyframe selection and export utilities

#### `select_keyframes_arcore.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `rotation_angle_deg(r_a, r_b)` | Two 3×3 rotations → relative angle in degrees. |
| `estimate_room_extent_from_arcore(frames, standoff_m=0.8, up_axis=1, floor_height_threshold_m=2.5)` | Transform frames → estimates trajectory floor bands, dilated horizontal footprint, per-floor dimensions and total area. |
| `compute_keyframe_budget(extent, total_frames)` | Estimated room extent and available count → low/high/target selection budget. |
| `select_keyframes_arcore(frames, target_count=None, min_translation_m=0.08, min_rotation_deg=4.0, standoff_m=0.8, sharpness_scores=None)` | Frames and optional budget/sharpness scores → selects geometrically spread frames, with local sharpness swaps; returns selected frames and metadata. |

#### `select_keyframes.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `rotation_angle_deg(R_a, R_b)` | Batch of 3×3 rotations and one rotation → relative angles in degrees. |
| `select_keyframes(frames, min_translation, min_angle_deg)` | Ordered transform frames and separation limits → greedy subset; a candidate is dropped only when both its position and rotation are close to a previously kept frame. |
| `main()` | Source path and optional separation limits → copies selected images to `images_keyframes/` and writes `transforms_keyframes.json`. |

#### `export_keyframes.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `registered_names(sparse_dir)` | COLMAP model directory → set of registered image basenames. |
| `sampson_rejects(db_path, sparse_dir, max_px)` | Match database/model/threshold → `{basename: median_pair_error_px}` for unsupported registered frames. |
| `filter_by_sampson(keep, rejects, max_reject_frac=...)` | Candidate names, rejects and cap → `(filtered_names, refused)`; refuses a suspiciously large rejection. |
| `_resize_one(args)` / `_link_or_copy(src, dst)` | Resize job tuple / source and destination → writes a resized image / hard-links with copy fallback. |
| `prune_model(sparse_dir, names)` | Model directory and image names → uses COLMAP `image_deleter` and converts the result back to text, removing observations/tracks too. |
| `export_keyframes(source_path, images_dir, transforms, sparse_dir, quality=95, max_sampson_px=None, db_path=None)` | Full image folder, transforms, model and optional Sampson settings → preserves originals as `images_all/`, exports registered keyframes to `images/`, `images_2/4/8/`, writes `transforms_keyframes.json`, returns frames. |

### Diagnostics, dense cloud and visualization

#### `colmap_diagnostics.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `parse_cameras_txt(path)`, `parse_images_txt(path)`, `parse_points3D_txt(path)` | COLMAP text file → camera, image/observation, or 3D point mappings. |
| `camera_K(cam)`, `camera_dist(cam)` | Parsed camera → intrinsic matrix or distortion parameters. |
| `rotation_delta_deg(R_a, R_b)` | Two rotations → geodesic angular difference in degrees. |
| `drift_report(init_images, refined_images, points3D, images_dir, out_dir, ...)` | Initial/refined models, points and paths/thresholds → pose drift statistics and diagnostic plots/files. |
| `_plot_drift(...)`, `_plot_trajectories(...)`, `_draw_reprojection_overlay(...)` | Report data, poses, points and paths → drift, trajectory or projected-cloud diagnostic images. |
| `reprojection_report(init_images, refined_images, cams_init, cams_ref, points3D, out_dir=None)` | Initial/refined poses/intrinsics and tracks → compares observed-point reprojection residuals under both models. |
| `_undistort(pts, cam)`, `_project_residuals(xyz, img, cam, obs)` | Pixel observations/camera or 3D track/image/camera/observations → ideal pinhole pixels or projected residuals. |
| `_sampson(F, pts1, pts2)` | Fundamental matrix and corresponding points → Sampson errors. |
| `_sampson_pairs(db_path, cams, images, min_matches=15)` | Database and model maps → yields verified adjacent-pair errors under refined poses and optional matcher control. |
| `per_frame_sampson(db_path, cams, images, min_matches=15)` | Database/model → median pair error per participating frame. |
| `sampson_report(db_path, cams, images, out_dir=None, min_matches=15)` | Database/model and optional output dir → independent epipolar consistency report and plots. |
| `write_line_ply(...)`, `write_pointcloud_ply(...)`, `write_camera_frustums_ply(...)` | Path plus geometry/colors (and frustum scale) → diagnostic PLY geometry. |
| `export_blender_ply(init_images, refined_images, points3D, out_dir)` | Models, points and output dir → exports colored paths/cloud/frustums for Blender inspection. |
| `run_all(db_path, init_dir, refined_dir, images_dir, out_dir, ...)` | Match DB and initial/refined model/image/report paths → runs available diagnostics and returns merged report. |

#### `densify_pointcloud.py`

Standalone PyTorch plane-sweep densifier; **not called by `step_colmap.py`**. It can overwrite the derived `sparse/0/points3D.ply`; keep a backup if the current cleaned initialization cloud must be retained.

| Function | Inputs → outputs and behavior |
| --- | --- |
| `load_cameras(sparse_dir, images_dir)` | Binary COLMAP model and images path → sorted camera records with intrinsics, poses, centers and image paths. |
| `select_neighbors(cams, i, num_neighbors, search_window, max_angle_deg=20)` | Camera list/index and selection limits → viewing-compatible neighbors spread over the available baselines. |
| `load_gray(cam, max_side=640)` | Camera record and optional size limit → grayscale tensor and resize scale. |
| `scaled_K(K, scale)` | Intrinsic matrix and image scale → scaled matrix. |
| `apply_mat(pts, M)` | Batched (...,3) tensor and 3×3 matrix → matrix-transformed tensor using elementwise operations. |
| `plane_sweep(ref, neighbors, depths)` | Reference and neighbor image/camera records plus candidate depths → winner-take-all depth and matching-cost maps. |
| `backproject(cam, depth_map, color_img)` | Camera, depth map and color tensor → flattened world-space points, estimated world-space normals and flattened supplied color values. |
| `estimate_scene_depth(sparse_dir, cams)` | Binary sparse model and cameras → `(5th_percentile_depth, 95th_percentile_depth)` from sampled positive camera-space point depths. |
| `voxel_dedup(xyz, rgb, nrm, voxel_size)` | Point attributes and voxel size → one representative per voxel. |
| `remove_outliers(xyz, rgb, nrm, nb_neighbors, std_ratio)` | Point attributes and statistical filter parameters → filtered point attributes. |
| `main()` | Source path and plane, neighbor, resolution, threshold, stride, voxel, outlier and depth options → estimates and writes a denser `points3D.ply`. |

#### `visualize_camera_path.py`

| Function | Inputs → outputs and behavior |
| --- | --- |
| `write_obj(path, point_clouds, paths)` | Output path, colored clouds and named colored trajectories → writes a viewable OBJ with geometry/material data. |
| `load_transforms_path(transforms_path)` | Transform JSON → camera-center path. |
| `load_colmap_path(sparse_dir)` | COLMAP text model → registered camera-center path. |
| `load_colmap_points(sparse_dir)` | COLMAP text model → sparse XYZ/RGB points. |
| `main()` | Source path, optional transform file and output path → exports combined capture path, reconstructed path and sparse cloud OBJ. |

#### `inspect_pose_alignment.py`

Interactive desktop inspector using the existing Open3D dependency. It reads a processed scan without changing files or creating pipeline outputs. `transforms.json` supplies the ARCore poses; `sparse/0/` supplies COLMAP poses and the tracked points from `points3D.txt`. Both pose sets must already share the world frame, as they do after this stage.

| Function / class | Inputs → outputs and behavior |
| --- | --- |
| `Pose`, `Frame` | Validated OpenCV camera-to-world pose, calibration and image dimensions; frame records pair sources by unique image basename and retain COLMAP point track IDs. |
| `camera_calibration(...)` | Perspective COLMAP model parameters → camera pose and OpenCV calibration, preserving each source's intrinsics and distortion. |
| `select_scene(workspace, scan=None)` | Session or scan path → selected processed scan; selects the first numbered scan unless `--scan` is supplied. |
| `load_frames(scene)` | Scan images, transforms and COLMAP text/binary model → naturally ordered paired frames. Direct COLMAP input can omit ARCore data. |
| `load_cloud(scene)` | COLMAP `points3D.txt` → finite colored Open3D point cloud and point-ID-to-row index. |
| `frustum_mask(xyz, pose)` | Standalone projection helper for world points and a camera, including lens distortion; it does not drive the viewer's incremental point display. |
| `camera_wireframe(pose, depth)` | Camera pose and display depth → Blender-style camera outline with a pyramid, image rectangle and triangular up marker. |
| `pose_delta(frame)` | Paired frame → camera-center distance in metres and rotation difference in degrees. |
| `line_set(points, lines, color)` | Vertices and edges → colored Open3D lines for camera outlines, trajectories and pose-pair connectors. |
| `PoseAlignmentViewer` | Frames, cloud and point index → side-by-side RGB and interactive 3D window; navigation accumulates the points assigned to each frame. |
| `main(argv=None)` | Workspace and optional scan name → opens the desktop viewer. |

## Usage

Run the production stage from the backend directory:

```bash
cd backend
.venv/bin/python 01_poses_refinment/step_colmap.py --workspace current_scene
.venv/bin/python 01_poses_refinment/step_colmap.py --workspace current_scene --max-workers 1
.venv/bin/python 01_poses_refinment/step_colmap.py --workspace current_scene --force
.venv/bin/python 01_poses_refinment/step_colmap.py --workspace current_scene --scans scan_1 scan_2 scan_6 --force
```

The stage uses the `colmap` executable found through the inherited `PATH`, matching the binary selected by the calling shell.

The main pipeline also runs it as:

```bash
.venv/bin/python run_pipeline.py --only-step colmap
```

Standalone inspection utilities (not run by the production step):

```bash
.venv/bin/python 02_depth_estimation/scene_extent.py --workspace current_scene/scan_0
.venv/bin/python 02_depth_estimation/floor_count.py --workspace current_scene/scan_0
.venv/bin/python 02_depth_estimation/topdown_view.py --workspace current_scene/scan_0
.venv/bin/python 02_depth_estimation/collapse_y_slice.py --workspace current_scene/scan_0
```

Open the interactive pose comparison from `backend/` on a desktop with a display:

```bash
.venv/bin/python 01_poses_refinment/inspect_pose_alignment.py --workspace current_scene --scan scan_0
# An individual scan folder also works:
.venv/bin/python 01_poses_refinment/inspect_pose_alignment.py --workspace current_scene/scan_0
```

The left pane shows the actual RGB image; the right pane shows both camera trajectories. ARCore camera outlines and paths are **blue**, COLMAP outlines and paths are **purple**. The selected camera is brighter and thicker; a yellow segment connects the selected ARCore/COLMAP pair. The point cloud starts empty. As you advance through naturally ordered images, the viewer adds and retains only points whose COLMAP track has an observation in the current image and an earlier image. COLMAP's final model does not store the frame when a point was first triangulated, so its second chronological observation is used as an incremental proxy. This makes early alignment changes visible while avoiding the misleading effect of showing every point in a camera frustum. Going back removes later point batches.

| Control | Action |
| --- | --- |
| Left / right arrows | Previous / next image, keeping the selected pose source. |
| Up / down arrows | Select COLMAP / ARCore for the same image. |
| `O` / Overview | Show the accumulated cloud, camera outlines and paths. |
| `V` / Camera view | Look through the selected pose with its own intrinsics and image aspect ratio; further navigation follows the selected camera. |
| Mouse | Orbit, pan and zoom in the 3D pane. |

The status line shows frame name, source, ARCore/COLMAP position and rotation differences, points added by the current frame, and the accumulated point count. A missing source is reported explicitly. Perspective PINHOLE, SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV and FULL_OPENCV camera models are supported. Camera view uses a pinhole renderer: nonzero lens distortion is not applied to the 3D rendering, so raw RGB edges may differ for distorted inputs.

Inspector geometry and pose-convention checks: `.venv/bin/pytest tests/test_pose_alignment_viewer.py -q`.

The module self-checks are in `test_pose_pipeline.py` and `test_densify_pointcloud.py`; the latter is a standalone synthetic plane-sweep check rather than a pytest test. Run tests from `backend/` with `.venv/bin/pytest 01_poses_refinment/`.

`test_pose_pipeline.py` contains `test_zoom_grouping()`, `test_pose_prior_roundtrip()`, `test_se3_exp()`, `test_multiview_warp()`, `test_neighbor_selection()`, `test_keyframe_export()` and `test_sampson_filter()`. Its `_StubCam` supplies a minimal test camera record. `test_densify_pointcloud.py` uses `synth_view(K, R, t, H, W)` to make synthetic pinhole images and checks recovered depth and backprojection in its `main()` self-check.

## Optimization and maintenance observations

- Scene-extent and floor diagnostics run after depth reconstruction and are documented under `02_depth_estimation/`; this COLMAP stage removes any stale copies of their old outputs.
- `select_keyframes.py` and `select_keyframes_arcore.py` are alternate selection policies, neither used here. The 200-SIFT-keypoint prefilter removes very low-feature ARCore images before matching, but SIFT extraction itself still runs on every input image; assess retained-image counts and registration coverage when changing this cutoff.
- `export_keyframes.py` is a separate post-registration export utility. It preserves all source images in `images_all/` and keeps the COLMAP model consistent with exported image folders. It is not run by the production step.
- `densify_pointcloud.py` is an optional, expensive plane-sweep path, while the production step only cleans COLMAP’s sparse cloud. Its local plane-sweep path uses PyTorch and can increase initialization density, but its output has different provenance and it overwrites `points3D.ply`; compare downstream reconstruction quality before making it automatic.
- `colmap_diagnostics.py` contains report-specific plotting and parsing helpers; its Sampson functions remain available to `export_keyframes.py` and standalone diagnostics, but the production step no longer uses them.
- Direct-COLMAP inputs carry no gravity direction, so up is estimated from the consensus camera-up direction. A scan with inconsistent camera roll may fail this estimate rather than produce a questionable alignment.
- Certified ingestion manifests contain hashes of the pre-refinement images and transforms. Since this step intentionally edits those files, those hashes continue to describe the ingested source, not the post-COLMAP scene.
- `project_history.md` is historical implementation context, not an input to the pipeline. `__init__.py` is empty and exposes no package API; numbered stage folders are loaded through the backend path bootstrap instead of normal dotted imports.

Optimization work should first profile the COLMAP subprocess, which is explicitly the long-running stage, and measure frame count, matching time, registration coverage and downstream cloud quality together. Reducing input frames or enabling dense stereo can change geometry and should be treated as a quality/throughput trade-off, not a free speed-up.
