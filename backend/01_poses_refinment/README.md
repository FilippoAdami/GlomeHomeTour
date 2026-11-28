# Pose Refinement and Scene Geometry

`01_poses_refinment` is backend pipeline step **1** (the project calls it `colmap`; the directory keeps its historical spelling). Multi-scan workspaces process COLMAP scans serially by default: the next scan starts matching and mapping while the previous scan's CPU-only calibration, sparse-cloud cleanup, and publication finish. This keeps one LightGlue model resident across scans. `--max-workers > 1` is an explicit concurrent mode and uses a separate process-local matcher cache per worker. For ARCore captures, reconstruction uses COLMAP with SIFT features and native PyTorch LightGlue matching (`SIFT_LIGHTGLUE`) on GPU (AMD ROCm / CUDA), falling back to CPU if GPU acceleration is unavailable. Images with fewer than 200 SIFT keypoints are excluded before matching and mapping. Direct-COLMAP captures keep their supplied poses and skip feature matching. Both routes prune unregistered model entries and frames with fewer than 30 triangulated 3D observations via an in-memory observation cascade. Every source image remains in `images/` for downstream compatibility, and Phase 1 also publishes hard-linked `registered_frames/` and `unregistered_frames/` folders via multithreaded staging to show the final registration split. Only registered frames receive camera poses in `transforms.json` and enter the sparse model. When ARCore metric calibration is reliable, the stage applies the metres-per-COLMAP-unit factor directly to sparse points and camera translations; the resulting sparse model, PLY and transforms are in metres. Without a reliable calibration—including direct-COLMAP input—the model remains in COLMAP units. The cloud is then cleaned and axis-aligned with minimum Y at zero, and the same rigid alignment is applied to the COLMAP poses. `metric_scale.json` records the calibration evidence; it is not a scale that later stages should apply again.

The production entry point is `step_colmap.py`. A single scan may have its result manifest at the workspace root; multi-scan ingestion writes one under each `scan_N/` folder. GPU LightGlue matching is implemented in `pytorch_lightglue_matcher.py` and invoked directly by `step_colmap.py`. Other files in this directory are standalone tools and are not invoked by the production step.

## Pipeline flow

```text
each ingestion_results.json + its relative image/pose/model paths
                    │
                    ├── source_format: arcore / arcore_app_certified
                    │     SIFT → remove <200-keypoint images → exhaustive LightGlue matching → COLMAP mapper
                    │
                    └── source_format: colmap
                          load supplied model → feature-count filter
                    │
                    ▼
          prune unregistered model entries and frames with <30 triangulated observations
          for ARCore: estimate scale from consistent early ARCore/COLMAP steps
          if reliable, scale sparse points and camera translations into metres
          clean cloud → align walls to X/Z and minimum cloud Y to zero
          apply rigid alignment to COLMAP poses
          ├── sparse/0/ contains registered cameras and the sparse 3D point cloud
          ├── transforms.json contains only registered camera poses
          ├── registered_frames/ contains registered source images
          ├── unregistered_frames/ contains images absent from the final model
          ├── frame_matches/ retains verified pair evidence for every source image
          └── images/ retains every source image for existing downstream steps
              └── Phase 2 uses registered poses; recovery can access all images
```

### Inputs and outputs

Each scan is selected from its `ingestion_results.json`; paths are relative to that scan. For ARCore captures, COLMAP initializes its shared camera from the recorded intrinsics (averaging focal lengths for `SIMPLE_PINHOLE`) and refines its focal length during reconstruction. SIFT features are matched by LightGlue by default. The default `--matcher exhaustive` tests every image pair. `--matcher spatial` remains available for sequential matching plus camera-position-based spatial matching; `--matcher sequential` uses only the temporal window. ARCore positions select candidate pairs only in spatial mode; poses and position priors are not passed to the mapper or bundle adjustment. `COLMAP_FEATURE_MATCHING_TYPE` and `COLMAP_FEATURE_MATCHING_USE_GPU` can override the feature matcher and its device for controlled runs. `images/` retains every input image for existing downstream steps; `registered_frames/` and `unregistered_frames/` provide separate hard-linked folders for the final registration split. The existing `transforms.json` supplies frame names, timestamps, and optional compass readings, then is rewritten with final COLMAP poses and intrinsics. The continuous `trajectory.csv` is retained as source capture metadata and is not transformed or used as a pose source. For direct COLMAP input, the supplied sparse model is filtered without remapping.

The matcher configuration is included in the Phase 1 input signature. Existing outputs from the previous matcher configuration are marked stale and will be rebuilt the next time Phase 1 runs.

#### Hybrid Stratified Pairing (Default Pair Search: Option 1 + Strategy 1 + Strategy 2)

For captures with $>50$ images, the engine defaults to **Hybrid Stratified Matching** combining:
1. **Tier-1 Native GPU Sequential Matcher ($k=15$):** Formulates the dense temporal visual chain with zero PyTorch overhead.
2. **Tier-2 DINOv2 Semantic Loop Closures with Anchor Subsampling ($S=2$):** Generates candidate pairs between alternating anchor frames ($S=2$) and non-local target frames using adaptive cosine similarity thresholds ($[0.35, 0.70]$), combined with **Sequential Gap Rescue** ($k=8$, $<20$ inliers) to strengthen weak visual segments.
3. **VIO Optical-Axis Candidate Gate (Strategy 1, $\theta_{\text{optical}} \le 65.0^\circ$):** Candidate non-local pairs proposed by DINOv2 are filtered by their VIO forward viewing vectors before matching:
   $$\theta_{\text{optical}} = \arccos\left(\mathbf{v}_i \cdot \mathbf{v}_j\right) \le 65.0^\circ$$
   Opposite or orthogonal views that cannot share a reliable planar perspective are rejected upfront, avoiding wasteful LightGlue inference and preventing perceptual aliasing across opposing room sides.
4. **GPU PyTorch LightGlue Matching:** Resolves deep transformer-based correspondence only on the surviving stratified candidate pairs, scaling quasi-linearly ($O(N)$) rather than quadratically ($O(N^2)$).
5. **VIO Relative-Rotation Consistency Filter (Strategy 2, $\Delta \theta \le 30.0^\circ$):** To eliminate perceptual aliasing and false loop closures caused by repetitive indoor structures (such as identical trim, baseboards, or symmetrical windows on perpendicular walls that fold $90^\circ$ corners in bundle adjustment), every non-local verified two-view geometry ($E$ matrix) is decomposed via `cv2.recoverPose`. The estimated relative rotation is verified against the capture device's physical VIO orientation:
   $$\Delta \theta = \arccos\left(\text{clip}\left(\frac{\text{tr}(\mathbf{R}_{\text{est}} \mathbf{R}_{\text{rel\_vio}}^T) - 1}{2}, -1, 1\right)\right)$$
   Any non-local pair with rotational discrepancy $\Delta \theta > 30.0^\circ$ is purged from the database prior to mapping, while strictly preserving the sequential tracking chain ($k \le 15$) to tolerate true rapid physical cornering.
6. **Pass 2 Targeted Exhaustive Rescue:** If any frames fail Pass 1 mapping ($\le \max(50, 20\%\text{ of scene})$), an automated rescue pass tests unregistered frames against registered frames via LightGlue under the same dual VIO gates ($\theta_{\text{optical}} \le 65^\circ$, $\Delta \theta \le 30^\circ$) to maximize reconstruction completeness.

Full brute-force exhaustive pairing remains available via `--force-exhaustive`.

Global Bundle Adjustment triggering ratios are tuned to `--Mapper.ba_global_frames_ratio 1.5`, `--Mapper.ba_global_points_ratio 1.5`, and `--Mapper.ba_global_max_refinements 1` to reduce full-scene Ceres Solver re-linearization overhead by $>30\%$ without compromising trajectory rigidity. An automatic trajectory outlier pruning filter (`COLMAP_MAX_TRAJECTORY_RADIUS=15.0m`, `COLMAP_MAX_CONSECUTIVE_STEP=5.0m`) eliminates unphysical fallback coordinate glitches.

PyTorch LightGlue matching (`pytorch_lightglue_matcher.py`) maintains a process-level resident model cache in GPU VRAM (`_MATCHER_CACHE`). The default serial scan schedule reuses those weights across scans and clears the cache after the final scan. Furthermore, `step_colmap.py` coordinates upfront multi-scan model staging: if any scans require DINOv2 visual embeddings, `step_panoptic2d.py` runs a batched upfront pass (SAM 2.1 Pass 1 across all scans, followed by DINOv2 Pass 2 across all scans) so neural weights are loaded exactly once rather than thrashing per scan. Each scan's CPU finalization (point cloud cleanup, alignment, and transforms staging) overlaps in a background thread with the next scan's GPU matching and mapping.

Every atomic stage duration (`feature_extraction_s`, `sequential_matching_s`, `dinov2_pairing_s`, `lightglue_matching_s`, `pass1_mapper_s`, `pass2_rescue_matching_s`, `pass2_mapper_s`, `calibration_cleanup_s`, `total_scan_s`) is recorded into both `<scan>/pipeline_stats.json` and the shared `<workspace>/pipeline_stats.json`. In addition, registration completeness ratios are logged for each scan: `registered_over_total` (`registered / total`) and `retained_over_registered` (`retained / registered`).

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
| `<scan>/ingestion_results.json` | Updated to `poses_format: colmap` and point `colmap_model_path` to `sparse/0` after this stage succeeds. `source_format` still records how ingestion received the capture. |
| `<scan>/colmap_stage_manifest.json` | Stage version, input-content signature, output model identity, and exact registered/unregistered image partition; used to detect stale or incomplete Phase-1 outputs before skipping a rerun. |

After editing text poses, the stage removes old binary and rig/frame records before
rebuilding the binary model. COLMAP infers fresh per-image frames from the final
image poses; stale `frames.txt` would otherwise override `images.txt`.

COLMAP reports and intermediate models stay in scratch storage. The image-only path retains its compact recovery match output under `frame_matches/`; the copied database is required when recovery needs the actual feature-index correspondence arrays. The registered/unregistered image folders use hard links created concurrently via `ThreadPoolExecutor` to avoid duplicating image storage. On ARCore-origin scans, images with fewer than 200 extracted SIFT keypoints are removed from the feature database before matching, saving matching and mapping work; this does not save feature-extraction time. The prefilter is not applied to direct-COLMAP scans, which skip SIFT extraction. Both routes then remove frames with fewer than 30 triangulated 3D observations. Rather than iteratively shelling out to COLMAP `image_deleter` and `model_converter`, the stage computes the full observation track pruning cascade in memory and executes a single model pruning pass. Monocular COLMAP starts with arbitrary scale; wall alignment and moving minimum Y to zero only set orientation and origin. A validated ARCore calibration converts the output to metres; direct-COLMAP inputs remain in arbitrary units. When it replaces a model, the stage clears downstream `depth`, `train`, and `mesh` completion records so the pipeline recomputes them, while leaving their existing artifacts on disk. By default scans are processed serially for COLMAP (`--max-workers 1`) while the previous scan's CPU cleanup and publication overlap the next scan's matching and mapping. Higher `--max-workers` values opt into concurrent `ProcessPoolExecutor` workers with separate process-local LightGlue caches.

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
| `scale_colmap_model(sparse_dir, scale)` | Text COLMAP model and metres-per-unit factor → multiplies point coordinates and camera translations uniformly, leaving rotations unchanged. |
| `_run_colmap(command)` | COLMAP argument list → runs the executable with the backend subprocess environment and raises on failure. |
| `discard_low_sift_images(database)` | COLMAP feature database → removes images and their extracted features when fewer than 200 keypoints were detected; returns rejected basenames before matching. |
| `discard_low_sift_images(database)` | COLMAP feature database → removes images and their extracted features when fewer than 200 keypoints were detected; returns rejected basenames before matching. |
| `run_image_only_colmap(images_dir, files, work_dir, matcher, frame_positions=None, camera_params=None, num_threads=None)` / `write_model_text(model_path, output_path)` | RGB images, ordered image list, scratch path, pair-search policy, and thread limits / source model and destination → extracts SIFT features, applies SIFT prefilter, matches with native PyTorch LightGlue on GPU by default (or fallback to COLMAP), maps without pose priors using bounded threads, chooses largest component, or converts model to text. |
| `compute_pruned_frames_cascade(sparse_dir, keep, min_obs=30)` | Sparse model and kept image names → simulates COLMAP 3D track degradation in memory to find all frames dropping below `min_obs` without running repeated subprocesses. |
| `prune_model(sparse_dir, names)` | Sparse model and dropped basenames → removes image observations/tracks with COLMAP `image_deleter`. |
| `prune_low_feature_frames(sparse_dir, keep)` | Sparse model and mutable kept-image set → uses in-memory track cascade to delete all frames falling below 30 registered 3D observations in a single pass; returns removed basenames. |
| `clean_point_cloud(sparse_dir)` | Filtered model → writes and returns voxel-deduplicated, statistical-outlier-filtered XYZ/RGB arrays. |
| `_rotation_to_up(up)`, `_alignment_transform(xyz, sparse_dir)`, `transform_colmap_model(...)`, `write_colmap_transforms(...)` | Up vector / cleaned cloud and model / model and frame timestamp metadata → builds the rigid transform, applies it to sparse points and camera poses, then writes an aligned transforms manifest from COLMAP. |
| `_image_files(images_dir)`, `_stage_images(...)`, `_commit_scene(...)` | Image folder and inputs → pre-creates parent directories and stages images in parallel (`ThreadPoolExecutor`), then atomically publishes outputs with the sparse model, pose files, and registration manifest. |
| `_remove_legacy_outputs(scene_dir)` | Scan folder → removes prior stage/debug outputs left by the older layout. |
| `_process_scene_worker(scene_dir, result_path, scratch_root, matcher, mapper_threads)` | Scan directory, manifests, and mapper threads → picklable worker executing full pipeline for one scan with buffered logging. |
| `process_scene(scene_dir, result_path, scratch_root, matcher, ctx)` | One scan and its ingestion result → runs image-only COLMAP for ARCore-origin images or filters an existing COLMAP model, then aligns and publishes outputs. |
| `_invalidate_downstream_stats(workspace, scene_dirs)` | Workspace and changed scans → removes stale depth/training/mesh completion records without deleting their files. |
| `main(argv=None)` | `--workspace`, `--matcher`, `--force`, `--max-workers` → runs Phase 1, serially by default or concurrently when `--max-workers > 1`, publishes the COLMAP sparse model and separate registered/unregistered image folders, and records aggregate pipeline stats. |

#### `pytorch_lightglue_matcher.py`

| Function / Class | Inputs → outputs and behavior |
| --- | --- |
| `GpuMatcherLock(lock_file)` | Context manager using `fcntl.flock` on `/tmp/glome_gpu_matching.lock` to serialize GPU matching between concurrent worker processes, ensuring 100% of VRAM is dedicated to the active scan and preventing multi-process OOM while other workers run CPU COLMAP Mapper. |
| `get_lightglue_matcher(features="sift", device="cuda", ...)` | Feature type, device, and confidence thresholds → returns a resident LightGlue model instance cached in `_MATCHER_CACHE`, avoiding redundant reloads across scans. |
| `run_pytorch_lightglue_matcher(database_path, pairs=None, min_matches=15, device="cuda", num_threads=None, max_keypoints=2048)` | COLMAP database path, candidate pairs, thread count, and keypoint ceiling → streams keypoints/descriptors from host RAM to GPU on-demand per pair, matches on ROCm/CUDA GPU in ~38ms/pair under `GpuMatcherLock`, writes to `matches` table, and verifies epipolar geometry via `colmap geometric_verifier`. |
| `ColmapDatabaseData` | Database path, max keypoints (default 2048) → loads affine keypoints and L2-normalized 128D descriptors into CPU host memory (bounding resident VRAM to < 50 MB) and caps keypoints by affine scale to bound transformer attention memory to < 70 MB. |
| `image_ids_to_pair_id(id1, id2)` / `pair_id_to_image_ids(pair_id)` | COLMAP image IDs ↔ `pair_id = id1 * 2147483647 + id2` bitpacking converter. |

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
