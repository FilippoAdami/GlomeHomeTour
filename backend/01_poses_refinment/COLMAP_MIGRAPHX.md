# COLMAP LightGlue on AMD GPUs

The project-local COLMAP build adds ONNX Runtime's MIGraphX provider. The scan
pipeline keeps SIFT LightGlue on CPU by default because MIGraphX is only faster
after compiling an exact input shape, and the keypoint counts change from pair
to pair. Set `COLMAP_FEATURE_MATCHING_USE_GPU=1` for a controlled GPU test; it
is not a practical full-scan setting on this toolchain.

## Build and activate

The build downloads COLMAP and the matching ONNX Runtime MIGraphX provider into
the ignored `agents_files/toolchains/` directory. It does not install Python
packages or system libraries.

```bash
backend/01_poses_refinment/build_colmap_migraphx.sh
source backend/01_poses_refinment/enable_colmap_migraphx.sh
colmap version
```

After activation, COLMAP subprocesses launched by `step_colmap.py` resolve to
the local binary. Feature extraction uses CPU SIFT. The scan pipeline uses
`SIFT_LIGHTGLUE` and CPU inference by default; guided matching is disabled
because COLMAP LightGlue does not implement guided geometric rematching. To
opt into MIGraphX for a controlled experiment, set `COLMAP_FEATURE_MATCHING_USE_GPU=1`
for the pipeline process.

Do not set a shared `ORT_MIGRAPHX_MODEL_CACHE_PATH` for a scan. In this build,
different runtime keypoint shapes produced the same cache filename; loading a
graph compiled for a smaller pair then aborted when asked to return outputs for
a larger pair. The cache is therefore disabled on activation. An isolated
cache directory can be set manually for a fixed-shape benchmark only, for
example by exporting `COLMAP_MIGRAPHX_MODEL_CACHE_PATH=/tmp/lightglue-cache`
before sourcing the activation script.

## Scan 4 LightGlue measurements

The measurements use the pair `frame_00000.jpg` / `frame_00002.jpg` from scan
4. CPU SIFT extraction produced 899 × 1,051 keypoints in the capped comparison
and 2,471 × 3,179 keypoints with an 8,192 feature cap. CPU and GPU outputs were
identical in both comparisons (the larger pair produced 423 raw matches and
378 geometrically verified inliers).

| Pair shape | CPU `Run` | MIGraphX cold `Run` | MIGraphX cached `Run` | End-to-end, CPU / cached GPU |
| --- | ---: | ---: | ---: | ---: |
| 899 × 1,051 | 0.88 s | 250.86 s | 2.41 s | 1.36 s / 4.07 s |
| 2,471 × 3,179 | 5.29 s | 274.13 s | 2.48 s | 5.83 s / 4.18 s |

The cold MIGraphX runs spent roughly 249 s and 272 s compiling their graphs.
The cached GPU path wins for the larger pair, but it only does so after a
multi-minute compile. A different keypoint shape cannot safely reuse the
compiled cache in this configuration, so a scan with many different pairs
would pay repeated compile costs or fail on a stale cache.

ROCm profiling of the cached 899 × 1,051 pair recorded 762 GPU kernel
dispatches totaling 20.6 ms, 2.8 ms of host-to-device copies, and 662 ms across
HIP API calls. The single inference also loaded and unloaded 633 GPU modules
(477 ms combined) and created streams for 102 ms. COLMAP measured 2.41 s inside
`Session::Run`, versus 0.88 s on CPU. The small pair is therefore latency- and
runtime-overhead-bound; its arithmetic is too small to amortize MIGraphX's
dispatch and module-management costs.

For this workload, CPU is the reliable default: it avoids per-shape compilation
and cache failures. MIGraphX remains useful for repeated large pairs when an
exact-shape compiled model is already available, but the current scan pipeline
does not have stable pair shapes to make that practical. One version caveat:
this local toolchain uses ONNX Runtime 1.27.1 with ROCm 7.1.1; ONNX Runtime's
published compatibility table lists 1.23.1 for ROCm 7.1. A matrix-listed build
has not been benchmarked here, so it could change the GPU timings.
