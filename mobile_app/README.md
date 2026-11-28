# Glome AR-Scan (Mobile Application)

The **Glome AR-Scan** Android application is the high-precision spatial capture client for the Glome 3D Gaussian Walkthrough Engine. It transforms commodity smartphones into metric photogrammetry and radiance field capture devices without requiring LiDAR hardware or external 360° cameras.

---

## 1. System Overview & Core Capabilities

* **Target Device Baseline:** Xiaomi Redmi Note 10S (`rosemary`, MediaTek Helio G95, Android 13 / API 33, ARCore 1.55).
* **Sensor Architecture:** Guided video capture on the Ultra-Wide ($0.5\times$) camera sensor paired with 6-DoF Visual-Inertial Odometry (VIO). Autofocus waits for a deliberate tap on the camera preview; it does not continuously refocus during a scan.
* **Hardware-Level Camera2 Overrides:** Manual exposure metering with locked shutter and ISO, locked white balance, disabled computational stabilization (EIS), and disabled digital lens distortion correction to preserve rigid perspective geometry.
* **Keyframe Decimation:** Motion and photometric gating writes keyframes only when camera moves $\ge 8\text{ cm}$ or rotates $\ge 6^\circ$ (capped at 5 Hz), preserving unbroken 60 Hz VIO pose streams in `trajectory.csv`.
* **Standardized Data Contracts (`shared/schemas/`):**
  * `transforms.json`: OpenCV pinhole camera model, intrinsic matrix $\mathbf{K}$, distortion parameters, and per-keyframe $4\times 4$ camera-to-world extrinsics.
  * `trajectory.csv`: Continuous 60 Hz VIO 6-DoF trajectory stream ($t_x, t_y, t_z, q_x, q_y, q_z, q_w$, tracking state).
  * `coverage_summary.json`: Quality diagnostics, voxel statistics, tracking loss events, and capture metrics.
  * `pointcloud.ply`: Binary little-endian XYZ point cloud; camera poses are in `trajectory.csv`. Finalization clips points to 6 m from the sampled camera path and applies statistical outlier removal (20 neighbors, 2σ threshold); clouds with 20 or fewer points skip SOR. Previews and Inspect 3D use the same filter.

---

## 2. Card-Based UI/UX Overhaul

The mobile application features a modern, clean, card-based interface designed for property and multi-room management:

### Property Management (`HomeActivity`)
* **Card-Based Property Listing:** Each property displays its address/title, room count, creation date, and status badges (e.g. `PROCESSED`).
* **Direct Actions:**
  * `Listing`: Opens property details and room breakdown.
  * `+ Add Room`: Launches capture flow directly into the property dataset with automatic ascending sequential naming (`Room ${max + 1}`).
  * `Delete`: Removes property records with real-time progress feedback.
* **In-session room changes & Inter-Room Transition Prompt:** `Next room` saves the finished room as its own session under the property, transitions to `State.TRANSITION`, and automatically displays an inter-room prompt allowing the operator to confirm or rename the upcoming room with the next sequential room number prefilled.

### Scan & Room Gallery (`PropertyDetailActivity` & `ScanGalleryActivity`)
* **Room Scan Cards:** Individual cards for each room scan displaying interactive dual-preview thumbnails, scan date, keyframe counts, coverage metrics, and status badges.
* **Multi-Session & Multi-Day Auto-Discovery (`syncPropertyRooms`):** Automatically scans on-disk and MediaStore storage to discover and register rooms/sessions taken across different days or capture loops, ensuring batch processing and property archives always account for all scans.
* **Dual-Preview Thumbnails & Horizontal Swipe Gesture (`ScanPreviewLoader` & `PointCloudPreviewGenerator`):**
  * **Default First Frame Photo:** Every scan card defaults to displaying the first keyframe photo of the scan, annotated with a `📷 Photo` indicator pill badge.
  * **Resulting 3D Point Cloud Snapshot:** Automatically renders an isometric 3D projection of the room's binary PLY point cloud, colored with an elevation Turbo colormap and camera trajectory breadcrumbs (with a fallback `☁️ 3D Pending` placeholder if not yet available).
  * **Interactive Flip Gesture:**
    * Swiping horizontally (left or right) on the thumbnail flips smoothly between the First Frame Photo (`📷 Photo`) and the 3D Point Cloud Preview (`☁️ 3D`) with directional sliding animations (`slide_in_right`/`slide_out_left` and `slide_in_left`/`slide_out_right`).
    * Tapping on the thumbnail also flips the view.
    * Touch disambiguation dynamically locks horizontal touch events (`requestDisallowInterceptTouchEvent(true)`) while preserving fluid vertical scrolling throughout the room list.
  * **Two-Tier Performance Caching:** Utilizes in-memory `LruCache` alongside persistent disk caching (`context.cacheDir`) for instantaneous, stutter-free scrolling.
  * **Multi-Source Archive Resolution:** Seamlessly resolves frames and point clouds across MediaStore zip archives, loose flat session files, app-private fallback directories, and unified property scan packages (`<address>_scan.zip`).
* **Per-Card Actions:**
  * **`Inspect 3D`:** Instantly launches the standalone 3D point cloud viewer to inspect room geometry and trajectory quality.
  * **`Add Geometry / Add Coverage` (`EXTRA_IS_ADDING_COVERAGE`):** Overlays the final keyframe from the previous scan as a semi-transparent viewfinder guide. In coverage extension mode, operators can capture arbitrary keyframes without being blocked by minimum keyframe or coverage thresholds.
  * **`Process`:** Initiates backend 3DGS and mesh reconstruction pipeline.
  * **`Delete`:** Removes scan data with progress tracking.

### Non-Reversible Pre-Processing Warning Banner (`dialog_process_confirmation.xml`)
To prevent accidental processing of incomplete or low-quality scans:
* When tapping **`Process`**, a confirmation modal appears warning the user:
  > *"Low-quality scans produce low-quality 3D tours. Processing is permanent and cannot be undone. Please ensure full coverage before proceeding."*
* **Direct Modal Actions:**
  * **`Inspect 3D`:** Jumps straight to the 3D Point Cloud Viewer to verify wall coverage and structural completeness.
  * **`Proceed / Upload`:** Confirms and initiates backend reconstruction.
  * **`Cancel`:** Aborts processing to allow taking additional geometry.

---

## 3. Standalone 3D Point Cloud Inspection Viewer

Located in `PointCloudViewerActivity` and rendered via `PointCloudRenderer`, this component provides a dedicated, high-performance OpenGL ES 2.0 inspection environment:

### Zero-Overhead Mobile Rendering Engine
* **Standalone Dark Canvas:** Opaque dark background (`#0B0E14`), decoupled from the AR scene, allowing users to inspect scans anywhere, anytime.
* **VBO GPU Caching:** Points and trajectories are uploaded directly to GPU Vertex Buffer Objects (`GL_STATIC_DRAW`).
* **Zero-Allocation Loop:** Pre-allocated FloatArrays and vectors eliminate garbage collection pauses during rendering.
* **On-Demand Rendering (`RENDERMODE_WHEN_DIRTY`):** Renders only on user touch in Orbit and Top-Down modes to conserve battery and avoid thermal throttling.

### Three Interactive Navigation Modes
1. **🔄 3D Orbit Mode:**
   * 1-finger drag: rotates camera around the room's geometric center.
   * 2-finger pinch: smooth, continuous scale zooming.
   * 2-finger drag: camera panning along the viewing plane.
   * `⌖ Center` button: instantly recenters camera to room midpoint.
2. **📐 Top-Down (Floorplan) Mode:**
  * Bird's-eye orthographic projection ($pitch = 89.9^\circ$).
   * Allows evaluating room perimeter, wall boundaries, furniture placement, and coverage holes.
   * Supports 2-finger pinch zoom and horizontal rotation.
3. **📱 Immersive Gyro Walk Mode:**
   * **1:1 Physical Look-Around:** Tilting the phone UP looks at the ceiling, tilting DOWN looks at the floor, and turning left/right rotates the room with 1:1 real-world physical correspondence.
   * **Magnetic Distortion Immunity (`Sensor.TYPE_GAME_ROTATION_VECTOR`):** Prioritizes gyroscope + accelerometer fusion over the magnetometer, completely eliminating erratic compass snaps caused by indoor electrical wiring and steel rebar.
   * **Mathematical Sensor Mapping:** Corrects Android's row-major $4\times 4$ sensor matrix layout to ARCore's $(+Y\text{ up}, -Z\text{ forward})$ coordinates:
     $$PC_X = -R[2], \quad PC_Y = -R[10], \quad PC_Z = R[6], \quad \vec{V}_{up, PC} = (R[1], R[9], -R[5])$$
   * **Touch-Drag Walking:**
     * 1-finger vertical swipe ($\Delta y$): walks forward/backward along current horizontal look direction (or top-of-phone direction when looking steep up/down).
     * 1-finger horizontal swipe ($\Delta x$): adjusts yaw heading offset (`gyroYawOffset`), enabling $360^\circ$ navigation while seated.
     * 2-finger drag: adjusts eye height ($walkY$) and horizontal strafe.
   * **Safety Clamping:** Walking translation is clamped within room bounding box margins ($[minX-0.5, maxX+0.5]$, $[minZ-0.5, maxZ+0.5]$), preventing accidental launches into empty space.
   * `⌖ Center` button: resets camera position back to room center at human eye height ($1.55\text{ m}$).

### Visual Display Controls
* **Solid Surface Point Cloud Shading:**
  * Uses a solid core disc fragment shader (`smoothstep(0.25, 0.04, distSq)`) with distance-adaptive sizing (`clamp(u_PointScale / dist, 6.0, 96.0)`).
  * Points merge into continuous, recognizable geometric surfaces rather than appearing as scattered dust.
  * **Point Size Presets (`⚪ Thick` button):** Tap to cycle between `⚪ Thick` ($72.0\text{f}$, default), `⚪ Max` ($105.0\text{f}$), and `⚪ Fine` ($42.0\text{f}$).
* **Subtle Trajectory Track (`🛤 Track` button):**
  * Rendered as an elegant, semi-transparent warm amber thread (`vec4(0.95, 0.78, 0.28, 0.38)`, $2.0\text{ px}$ width).
  * Tap the `🛤 Track` button on the top bar to toggle trajectory visibility ON or OFF dynamically.
* **Dynamic Color Mode Toggle (`🎨 Color` / `🎨 RGB` / `🎨 Height` button):**
  * Tap to alternate between the **Height-Based Turbo Color Ramp** and **Photorealistic RGB Colors** sampled directly from camera frames during capture.
  * **Height-Based Turbo Color Ramp:**
    * Automatically maps point elevation ($Y$-axis) across a 5-stop color gradient:
      * Floor: Deep Navy (`#1433A6`) $\rightarrow$ Cyan (`#00BFE6`)
      * Eye Level: Emerald Green (`#1FD966`) $\rightarrow$ Warm Yellow (`#F2D933`)
      * Ceiling: Coral Red (`#F25940`)
  * **Real RGB Vertex Colors:**
    * Renders true environmental colors extracted from camera YUV buffers during keyframe triangulation.
* **Tracking Loss Informational Banner:**
  * When `coverage_summary.json` reports $\ge 1$ tracking loss events during scan capture, the viewer automatically displays a non-intrusive warning banner:
    > *"⚠️ Tracking was lost during this scan. Alignment preview may show slight distortion, but cloud 3D reconstruction automatically corrects and refines room alignment. Please verify that all desired room areas are present."*
  * Dismissible with a single tap (`✕`) while keeping the scan accessible.
* **Outlier clipping:** The viewer and card preview discard points beyond the padded camera-path bounds; this keeps distant reconstruction spikes from setting the room scale, colors, and gyro-walk limits.
  * The path bounds extend 4 m horizontally and 3 m vertically; this can omit unusually distant geometry in very large rooms.

---

## 4. Point Cloud Accumulation & Storage Pipeline

* **`ScanPointCloudAccumulator.kt`:**
  * Utilizes a spatial hash voxel grid ($3.5\text{ cm}$) to deduplicate points in $\mathcal{O}(1)$ time without per-frame heap allocations.
  * Caps maximum point memory at 60,000 points to preserve GPU vertex throughput.
  * Records camera positions every $\ge 8\text{ cm}$ and rejects pose jumps over 0.5 m.
* **Flexible Binary PLY Format:**
  * Reads and writes binary little-endian PLY files (`format binary_little_endian 1.0`).
  * Supports both 12-byte float XYZ and 16-byte float XYZ + uchar RGBA layouts.
  * Fully interoperable with backend COLMAP reconstructions via `backend/Utilities/convert_colmap_to_mobile_pointcloud.py`.

---

## 5. Live Viewport Tracking & Scan-Phase Resilience

The scan phase uses real-time visual-inertial tracking and multi-view ray triangulation to render feature points and assist the user in achieving dense coverage:

### Dynamic Visual Voxel Grid Decimation (`FeatureParallaxTracker.kt`)
* **Expanded Capacity:** Tracks up to **60,000 verified landmarks** and **4,096 active candidates** (up from 8,192).
* **Zero-Allocation Spatial Hash Decimation:** An epoch-based spatial hash grid (`exportGridKeys`, `exportGridEpochs`, `exportEpoch`) tracks cell occupancy in $\mathcal{O}(1)$ time without per-frame heap allocations.
* **Dynamic Voxel Sizing:** When the number of verified landmarks exceeds the active vertex budget, landmarks are downsampled uniformly across 3D voxels starting at `INITIAL_VISUAL_VOXEL_SIZE_M = 0.05m`. If density remains above budget, voxel size dynamically expands (`v *= 1.35f`) to ensure smooth, uniform coverage across the entire room.
* **Scan Integrity Preservation:** Viewport decimation only affects live point sprite rendering — **no points are deleted from the scan dataset, trajectory, or internal memory**.
* **Candidate Protection:** Guaranteed budget reserved for active candidate features (orange/amber dots), ensuring active visual feedback in new viewpoints is never starved by dense previously-visited areas. Newly promoted green landmarks (`landmarkPromoteTimeNs > nowNs - 1.2s`) always bypass decimation for immediate feedback.

### Scan-Phase Performance & Robustness Optimizations
* **Doorway Loop Closure Resilience & Flexible Finish (`CaptureActivity.kt`):**
  * Loop closure checks horizontal ground-plane distance ($XZ \le 1.0\text{ m}$) with a generous vertical tolerance ($Y \le 1.8\text{ m}$), preventing false rejections caused by natural hand posture or elevation changes when returning to the starting doorway.
  * **Flexible Finish Anywhere on Tracking Loss:** If tracking was lost $\ge 1$ times during a room scan, loop closure back to the initial doorway is bypassed, allowing the operator to finish anywhere once basic keyframes and points are met.
* **MiniMap UI Performance & Crisp Dot Sizing (`MiniMapView.kt`):**
  * Strided spatial decimation caps active minimap points to $\le 3,000$ points on the main UI thread, preserving a fluid 60 fps during multi-room scans.
  * Reduced point dot radius (`minPtRadius = 0.9f * density`) and refined line strokes deliver crisp, detailed floorplan and trajectory visualization.
  * Precomputes and reuses a persistent circular `clipPath` in `onSizeChanged()`, eliminating per-frame heap allocations inside `onDraw()`.
* **Zero-Freeze Session Finalization (`ScanPointCloudAccumulator.kt` & `CaptureActivity.kt`):**
  * `snapshot()` creates an instantaneous (<0.1 ms) data copy of the point cloud and camera trajectory.
  * Trajectory clipping (`clipToTrajectory()`) and binary PLY export are offloaded to a background thread pool, eliminating the 1.5–3s GL render freeze when tapping "Finish Scan".
* **Concurrency & Resource Safety:**
  * Synchronized mutex locks (`landmarkLock`) in `FeatureParallaxTracker` prevent race conditions between the ARCore GL render thread and UI threads.
  * Top-level `try-finally` safety guards in `CaptureActivity.onFrame()` guarantee native camera `Image` hardware buffers are closed immediately, preventing camera HAL starvation.
  * Explicit `relocThread.quitSafely()` cleanup in `onDestroy()` prevents background thread leaks on activity rotation or recreation.

---

## 6. Cloud Identity, Automated Ingestion & One-Tap Sharing

Connecting the mobile capture client directly to the Glome SaaS backend transforms it into an end-to-end commercial property marketing tool:

### 1. Cloud Identity & Multi-Tenant Organization (`GlomeAuthManager.kt` & `AccountActivity.kt`)
* **Session Management:** Secure token persistence, auto-login, and credential management interoperating with backend `/api/auth/*` and `/api/org/*`.
* **Account Screen (`AccountActivity`):**
  * Displays user profile with dynamic initials avatar, display name, and email.
  * Shows Brokerage/Organization name, role pill (`ROLE: ADMIN`, `ROLE: AGENT`), and plan badge (`PRO PLAN`, `FREE PLAN`).
  * Cloud endpoint selector to switch seamlessly between production cloud servers and local test environments.
* **Remote Property Sync:** Properties created or processed across the organization automatically synchronize to `HomeActivity` with cloud status badges (`UPLOADING`, `PROCESSING`, `READY TO SHARE`).

### 2. Automated Background Ingestion & Reconstruction Tracker (`ScanUploadWorker.kt` & `PipelineTracker.kt`)
* **Resilient Background Uploads via Android `WorkManager`:**
  * Packages unified property archives (`<address>_scan.zip`) and uploads in the background.
  * Automatically handles device sleep, app switching, and network retries with `NetworkType.CONNECTED` constraints.
  * Emits real-time progress notifications in the Android notification drawer.
* **Live Pipeline Progress Card (`PropertyDetailActivity`):**
  * Live status card polls `/api/properties/{id}/pipeline` during active reconstruction.
  * Tracks individual pipeline stages:
    1. *Archive Ingestion & Certification*
    2. *Pose Refinement & VIO Optimization*
    3. *FastGS Radiance Field Training*
    4. *3D Mesh & Floorplan Extraction*
    5. *Web Artifacts Generation*
  * Automatically switches to *"View mesh and Gaussian splat"* and enables tour sharing when processing finishes.

### 3. One-Tap Sharing & Native ZIP Archive Dispatch (`ShareTourDialog.kt` & `QrCodeGenerator.kt`)
* **Native Formatted ZIP File Dispatch (`btnShareZip`):**
  * Replaces plain localhost link text with a dedicated **`📤 Share Processed Scan (.ZIP)`** action.
  * Formats all scans in the property into a unified ZIP archive (`${cleanAddress}_scan.zip`).
  * Resolves naming concurrency into ascending sequential scan folders (`scan_0/`, `scan_1/`, etc.) with individual `transforms.json`, `trajectory.csv`, `pointcloud.ply`, and `coverage_summary.json`.
  * Triggers Android's native share sheet (`Intent.ACTION_SEND`, `application/zip`) via `FileProvider`, enabling direct sharing to Telegram, WhatsApp, Google Drive, Email, or Files.
* **Zero-Dependency On-Device QR Matrix Encoder:**
  * Fast, deterministic implementation of ISO/IEC 18004:2006 QR Code generation in pure Kotlin.
  * Renders vector-sharp, high-contrast QR codes directly into Android `Bitmap`s without third-party binary bloat.
* **Interactive Share Modal (`dialog_share_tour.xml`):**
  * **On-Screen QR Code:** Sized and padded for immediate scanning by prospective buyers or clients at open houses.
  * **Web Tour URL:** Direct short-link (`/tour/<shareId>`) with 1-tap clipboard copying.
  * **MLS Embed Code:** Ready-to-paste responsive `<iframe>` code configured for Zillow, Realtor.com, and MLS listing portals.
  * **System Share Sheet:** Triggers native Android sharing for web links and raw packages.

### 4. Tracking Loss Logging, Real RGB Colors & Global Chunk Realignment (`ChunkRealignmentEngine.kt`)
* **Tracking Loss & Recovery Registration in `transforms.json`:**
  * Exact timestamps, camera positions, and frame indices logged in `"tracking_loss_events"`.
  * Sequential sub-scan chunks tracked in `"tracking_chunks"` with per-frame `"chunk_id"`.
  * Allows offline backend and mobile on-device engines to partition trajectory and geometry into contiguous chunks.
* **Full Real RGB Colors in 3D Point Cloud View:**
  * In live capture, points added on odd frames without decoded CPU images are no longer permanently grey (180, 180, 180): subsequent real RGB samples update existing voxel colors in-place.
  * For legacy scans captured before vertex colors were supported, `PointCloudViewerActivity` runs an on-demand fallback colorizer that projects uncolored 3D points into keyframe camera frustums, samples pixel colors from downsampled keyframe bitmaps, and persists the colored `pointcloud.ply`.
* **On-Device Global Chunk Realignment Engine:**
  * Detects tracking loss events and multiple tracking chunks upon opening a scan in `PointCloudViewerActivity`.
  * Performs sub-millisecond voxel downsampling, spatial hash grid radius queries, and robust 3D ICP with closed-form Kabsch $3\times 3$ SVD and Huber loss weighting.
  * Validates inlier ratio ($\ge 20\%$) and RMS error ($\le 12\text{ cm}$) before accepting alignment to guarantee that non-overlapping chunks are never distorted.
  * **Persistent Multi-File Updates:** Updates the 3D viewer in-memory and persistently transforms:
    1. Camera-to-world ($c2w$) poses in `transforms.json` with `"realigned": true` flags.
    2. Camera positions and quaternions in `trajectory.csv`.
    3. Realigned point cloud coordinates in `pointcloud.ply`.
    4. Surfacing an informational banner in the 3D inspection viewer.

---

## 7. Building, Testing & Deployment

### Prerequisites
* Android Studio Iguana / Jellyfish or Gradle command-line tools.
* Android SDK Platform 34, Build Tools 34.0.0.
* JDK 17.
* ADB with USB debugging enabled on a connected physical device.

### Gradle Commands
```bash
# Navigate to the Android project root
cd mobile_app/mobile/android

# Run unit tests (including accumulator, concurrency, QR, and pipeline tests)
./gradlew testDebugUnitTest

# Assemble debug APK
./gradlew assembleDebug

# Build and install directly onto connected device
./gradlew installDebug
```

### Launching via ADB (Testing)
```bash
# Launch main property dashboard
adb shell am start -n com.glomehometour.arscan/.HomeActivity

# Launch Account & Workspace screen
adb shell am start -n com.glomehometour.arscan/.AccountActivity

# Launch standalone 3D point cloud inspection directly
adb shell am start -n com.glomehometour.arscan/.PointCloudViewerActivity \
  --es session_name "scan_20261024_164826" \
  --es scan_folder "scan_0" \
  --es room_name "Bedroom"
```

### End-to-End Cloud Services & ADB Reverse Setup
To test full cloud sync and sharing between a connected Android phone and local services:
```bash
# 1. Start local backend and web app
./start_glome.sh

# 2. Reverse port forward host API and Web App to the connected phone
adb reverse tcp:8000 tcp:8000
adb reverse tcp:5173 tcp:5173

# 3. Run automated integration test suite
backend/.venv/bin/python backend/test_e2e_integration.py
```
Default agent credentials for local testing: `agent@example.com` / `Password123!`.



