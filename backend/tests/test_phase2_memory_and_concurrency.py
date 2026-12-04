"""Tests for Phase 02 bounded-memory, VRAM-budgeted LRU, and concurrency hardening."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import clean_depth_maps
import depth_priors
import initialization
import local_depth_alignment
import step_depth
from package_loader import CameraIntrinsics


def _intrinsics(w: int = 80, h: int = 60, fx: float = 80.0) -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_model="OPENCV",
        fl_x=fx,
        fl_y=fx,
        cx=w / 2.0,
        cy=h / 2.0,
        w=w,
        h=h,
        camera_angle_x=0.8,
        k1=0.0,
        k2=0.0,
        p1=0.0,
        p2=0.0,
    )


def _gl_c2w(tx: float, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return m


def _cv_w2c(tx: float, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 3] = -tx
    m[1, 3] = -ty
    m[2, 3] = -tz
    return m


def _pinhole_K(w: int = 80, h: int = 60, fx: float = 80.0) -> np.ndarray:
    return np.array(
        [[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def test_gpu_multiview_lru_eviction_equivalence_and_float16_normals():
    # 20 frames of 1024x1024 float32 => 4 MB/frame -> 64 MB budget => max_cached=16 < 20 (forces eviction)
    h, w, n = 1024, 1024, 20
    intr = _intrinsics(w=w, h=h, fx=900.0)
    c2ws = np.stack([_gl_c2w(i * 0.05) for i in range(n)], axis=0)
    depths = [
        np.full((h, w), 2.0 + 0.01 * ((i % 3) - 1), dtype=np.float16)
        for i in range(n)
    ]
    # Mismatched-shape float16 normals force cv2.resize on normal_maps
    normals = [
        np.tile(np.array([[[0.0, 0.0, 1.0]]], dtype=np.float16), (h // 4, w // 4, 1))
        for _ in range(n)
    ]

    ref_evict, stats_evict = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        depths,
        c2ws,
        intr,
        normal_maps=normals,
        max_neighbors=4,
        device="cpu",
        vram_cache_budget_mb=64,
    )
    ref_full, stats_full = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        depths,
        c2ws,
        intr,
        normal_maps=normals,
        max_neighbors=4,
        device="cpu",
        vram_cache_budget_mb=512,
    )
    assert stats_evict == stats_full
    for a, b in zip(ref_evict, ref_full):
        assert np.allclose(a, b, atol=1e-6)

    if torch.cuda.is_available():
        gpu_evict, gstats_evict = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
            depths,
            c2ws,
            intr,
            normal_maps=normals,
            max_neighbors=4,
            device="cuda",
            vram_cache_budget_mb=64,
        )
        gpu_full, gstats_full = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
            depths,
            c2ws,
            intr,
            normal_maps=normals,
            max_neighbors=4,
            device="cuda",
            vram_cache_budget_mb=512,
        )
        assert gstats_evict == gstats_full
        for a, b in zip(gpu_evict, gpu_full):
            assert np.allclose(a, b, atol=1e-6)
        assert gstats_evict["freespace"] == stats_full["freespace"]


def test_disk_normal_cache_lru_and_lazy_surfel_init(tmp_path: Path, monkeypatch):
    names = [f"frame_{i:02d}.png" for i in range(5)]
    cache_dir = tmp_path / "_geom_normals_cache"
    cache_dir.mkdir()
    for name in names[:4]:
        arr = np.tile(np.array([[[0.0, 0.0, 1.0]]], dtype=np.float16), (30, 40, 1))
        np.save(cache_dir / f"{Path(name).stem}.npy", arr)

    cache = step_depth._DiskNormalCache(cache_dir, names, cache_size=2)
    assert cache.is_lazy_cache is True
    assert cache.has_frame(0) is True
    assert cache.has_frame(4) is False
    assert cache[4] is None

    # Access order exercises bounded LRU eviction (max 2 cached entries)
    _ = cache[0]
    _ = cache[1]
    _ = cache[2]
    assert len(cache._cache) == 2
    assert 0 not in cache._cache

    calls: list[int] = []
    orig_normals = depth_priors.compute_surface_normals

    def _counting_normals(dmap, intr, device=None):
        calls.append(1)
        return orig_normals(dmap, intr, device="cpu")

    monkeypatch.setattr(initialization, "compute_surface_normals", _counting_normals)

    intr = _intrinsics(w=40, h=30, fx=40.0)
    rgb = np.full((30, 40, 3), 180, dtype=np.uint8)
    kfs = [
        SimpleNamespace(
            image_id=i,
            file_path=names[i],
            transform_matrix=_gl_c2w(i * 0.08),
            load_image_rgb=lambda im=rgb: im,
        )
        for i in range(5)
    ]
    depths = [np.full((30, 40), 2.5, dtype=np.float32) for _ in range(5)]
    init = initialization.SurfelCloudInitializer(
        enable_tube_collapse=False,
        enable_freespace_filter=False,
        enable_normal_consensus=True,
        enable_hybrid_sampling=False,
        min_consensus=0,
        normal_device="cpu",
    )
    cloud = init.initialize_from_keyframes(kfs, depths, intr, normal_maps=cache)
    assert len(cloud) > 0
    # Only the 1 missing frame (index 4) should trigger compute_surface_normals
    assert len(calls) == 1


def test_fuse_and_align_low_memory_equivalence():
    n_frames = 9
    h, w = 60, 80
    K = _pinhole_K(w=w, h=h, fx=80.0)
    names = [f"f{i}.png" for i in range(n_frames)]
    w2cs = np.stack([_cv_w2c(i * 0.12) for i in range(n_frames)], axis=0)
    windows = [(0, 6), (3, 9)]
    true_depth = np.full((h, w), 2.5, dtype=np.float32)

    def _make_chunks():
        chunks = [
            [(true_depth / 1.0).astype(np.float16) for _ in range(6)],
            [(true_depth / 1.4).astype(np.float16) for _ in range(6)],
        ]
        confs = [
            [np.ones((h, w), dtype=np.float16) for _ in range(6)],
            [np.ones((h, w), dtype=np.float16) for _ in range(6)],
        ]
        return chunks, confs

    est = depth_priors.DepthPriorEstimator(device="cpu", process_res=60)
    est._is_mock = False
    est._use_da3 = False

    c_ref, conf_ref = _make_chunks()
    d_ref, c_out_ref, u_out_ref = est.fuse_depth_windows(
        windows,
        c_ref,
        conf_ref,
        n_frames,
        window_align_fn=lambda win, ch: local_depth_alignment.align_window_predictions(
            win, ch, names, w2cs, K, device="cpu",
        )[0],
    )
    assert c_out_ref is not None and len(c_out_ref) == n_frames
    assert len(u_out_ref) == n_frames

    c_low, conf_low = _make_chunks()
    d_low, c_out_low, u_out_low = est.fuse_depth_windows(
        windows,
        c_low,
        conf_low,
        n_frames,
        window_align_fn=lambda win, ch: local_depth_alignment.align_window_predictions(
            win, ch, names, w2cs, K, device="cpu", output_dtype=np.float16, consume_inputs=True,
        )[0],
        return_conf=False,
        return_uncertainty=False,
        consume_inputs=True,
        working_dtype=np.float16,
    )
    assert c_out_low is None
    assert u_out_low == []
    assert c_low == [] and conf_low == []
    for a, b in zip(d_ref, d_low):
        assert np.allclose(a, b, rtol=1e-2, atol=1e-2)


def _write_transforms(scan: Path, image_names: list[str], w: int = 32, h: int = 24) -> None:
    (scan / "transforms.json").write_text(json.dumps({
        "schema_version": "1.0.0",
        "camera_model": "OPENCV",
        "fl_x": 30.0,
        "fl_y": 30.0,
        "cx": w / 2.0,
        "cy": h / 2.0,
        "w": w,
        "h": h,
        "camera_angle_x": 0.9,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": [
            {
                "file_path": f"images/{name}",
                "timestamp_ns": i * 1_000_000_000,
                "fl_x": 30.0,
                "fl_y": 30.0,
                "cx": w / 2.0,
                "cy": h / 2.0,
                "transform_matrix": np.eye(4).tolist(),
            }
            for i, name in enumerate(image_names)
        ],
    }))


def test_stablenormal_loop_raises_save_errors_and_return_maps_false(tmp_path: Path):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    (scan / "depth").mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (32, 24), (120, 130, 140)).save(scan / "images" / f"f{i}.png")
    _write_transforms(scan, ["f0.png", "f1.png"])
    np.savez(
        scan / "depth" / "poses_da3.npz",
        names=np.array(["f0.png", "f1.png"]),
        w2c=np.repeat(np.eye(4)[None], 2, axis=0),
    )

    class _MockNormalEst:
        def estimate_normal(self, rgb):
            out = np.zeros((*rgb.shape[:2], 3), dtype=np.float32)
            out[..., 2] = -1.0
            return out

    # 1. Error in save_fn must propagate out of _run_stablenormal_loop
    with pytest.raises(RuntimeError, match="disk full"):
        step_depth._run_stablenormal_loop(
            _MockNormalEst(),
            ["f0.png"],
            [np.zeros((24, 32, 3), dtype=np.uint8)],
            None,
            lambda *_args: (_ for _ in ()).throw(RuntimeError("disk full")),
        )

    # 2. return_maps=False saves .npy files to disk and returns empty list
    ctx = step_depth.StepContext("test", scan)
    maps, _ = step_depth.run_scan_normal_estimation(
        scan,
        ctx,
        normal_estimator=_MockNormalEst(),
        normal_model="stablenormal",
        return_maps=False,
    )
    assert maps == []
    assert (scan / "depth" / "normal_maps" / "f0.npy").is_file()
    assert (scan / "depth" / "normal_maps" / "f1.npy").is_file()


def test_registered_pipeline_uses_cpu_window_alignment_and_recovered_normals_filter(
    tmp_path: Path, monkeypatch
):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    (scan / "sparse" / "0").mkdir(parents=True)
    Image.new("RGB", (32, 24), (100, 110, 120)).save(scan / "images" / "f0.png")
    (scan / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 32 24 30 30 16 12\n")
    (scan / "sparse" / "0" / "images.txt").write_text("1 1 0 0 0 0 0 0 1 f0.png\n\n")
    (scan / "sparse" / "0" / "points3D.txt").write_text("")
    _write_transforms(scan, ["f0.png"])

    # 1. Check run_scan_depth_estimation calls align_window_predictions with device="cpu"
    align_devices: list[str] = []

    def _fake_align(windows, chunks, names, w2c, K, **kwargs):
        align_devices.append(kwargs.get("device"))
        return chunks, {"depth_rejected": []}

    monkeypatch.setattr(step_depth, "align_window_predictions", _fake_align)

    class _FakeEst:
        device = "cpu"
        min_depth = 0.05
        max_depth = 50.0
        da3_model = None

        def fuse_depth_windows(self, windows, depths, confs, n_frames, **kwargs):
            aligned = kwargs["window_align_fn"](windows, depths)
            return [aligned[0][0].astype(np.float32)], None, []

    ctx = step_depth.StepContext("test", scan)
    step_depth.run_scan_depth_estimation(
        scan,
        ctx,
        estimator=_FakeEst(),
        precomputed_predictions={
            "windows": [(0, 1)],
            "depths": [[np.full((24, 32), 2.0, dtype=np.float16)]],
            "confidences": [[None]],
        },
        write_raw_maps=False,
    )
    assert align_devices == ["cpu"]

    # 2. Check normal_scenes preserves _missing_recovered_normal_rows after StableNormal init
    called_normal_scans: list[Path] = []

    monkeypatch.setattr(
        step_depth,
        "run_scan_depth_estimation",
        lambda workspace, **kwargs: (
            (workspace / "depth").mkdir(exist_ok=True),
            (workspace / "depth" / "poses_da3.npz").exists() or np.savez(
                workspace / "depth" / "poses_da3.npz",
                names=np.array(["f0.png"]),
                w2c=np.eye(4)[None],
            ),
            ([], ["f0.png"], np.eye(4)[None], np.eye(3)[None], {}),
        )[-1] if not kwargs.get("defer_window_alignment") else ([np.full((24, 32), 2.0, dtype=np.float32)],),
    )
    monkeypatch.setattr(step_depth, "_prepare_registered_scan_cpu", lambda *a, **kw: {
        "scan": scan.name, "registered_frame_count": 1, "depth_accepted_frame_count": 1,
        "candidate_count": 0, "ordered_frames": [],
    })
    monkeypatch.setattr(step_depth, "_assemble_registered_scan_cpu", lambda *a, **kw: {
        "scan": scan.name, "registered_frame_count": 1, "depth_accepted_frame_count": 1,
        "candidate_count": 0, "ordered_frames": [],
    })
    monkeypatch.setattr(step_depth, "_write_frame_recovery_order", lambda *a, **kw: None)
    monkeypatch.setattr(
        step_depth,
        "_phase2_cache_state",
        lambda *a, **kw: {"raw": False, "clean": True, "normals": True, "cloud": True},
    )
    monkeypatch.setattr(
        step_depth,
        "_missing_recovered_normal_rows",
        lambda ws: [{"name": "rec.png", "image_path": ws / "images" / "f0.png", "recovered_data": None}],
    )
    monkeypatch.setattr(step_depth, "_cached_stablenormal_revision", lambda: "rev-1")
    monkeypatch.setattr(
        step_depth,
        "run_scan_normal_estimation",
        lambda workspace, ctx, **kwargs: called_normal_scans.append(workspace) or ([], {}),
    )

    class _MockSN:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    import stable_normal
    monkeypatch.setattr(stable_normal, "StableNormalEstimator", _MockSN)

    args = SimpleNamespace(
        workspace=str(tmp_path),
        substep="all",
        chunk_size=6,
        overlap=3,
        process_res=756,
        enable_guided_filter=False,
        enable_sparse_anchor=False,
        enable_global_depth_graph=False,
        enable_tsdf=False,
        normal_model="stablenormal",
        normal_res=768,
        force=False,
        debug_output=False,
        min_consensus=1,
        max_grazing_angle=85.0,
        no_normal_consensus=False,
        no_saturation_mask=False,
        enable_freespace_filter=True,
        no_freespace_filter=False,
        max_freespace_violations=2,
        enable_tube_collapse=True,
        tube_radius=0.01,
        tube_length=0.15,
        enable_multiscale_pyramid=False,
        enable_hybrid_sampling=True,
        hybrid_energy_threshold=0.08,
        hybrid_coarse_stride=3,
        no_plane_diagnostics=True,
        enable_plane_regularization=False,
        plane_fill_spacing=0.05,
        fill_min_dist=0.03,
        enable_storeys=False,
    )
    cache_ctx = {
        scan: {
            "workspace": scan,
            "pose_names": ["f0.png"],
            "w2c": np.eye(4)[None],
            "intrinsics": np.eye(3)[None],
            "model_revision": "da3-1",
            "normal_model_revision": "rev-1",
            "signature": "sig-1",
        }
    }
    monkeypatch.setattr(step_depth, "_phase2_run_signature", lambda *a, **kw: "sig-1")
    step_depth._run_registered_scan_pipeline(
        [scan], args, cache_ctx, {}, ctx, "all", all_scenes=[scan],
    )
    assert called_normal_scans == [scan]


def test_compute_surface_normals_cpu_and_gpu_consistency():
    h, w = 96, 128
    intr = _intrinsics(w=w, h=h, fx=100.0)
    y_g, x_g = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = 2.0 + 0.3 * ((x_g - w / 2.0) / 100.0)
    n_cpu = depth_priors.compute_surface_normals(depth, intr, device="cpu")
    assert n_cpu.dtype == np.float32
    assert n_cpu.shape == (h, w, 3)
    assert np.isfinite(n_cpu).all()
    if torch.cuda.is_available():
        n_gpu = depth_priors.compute_surface_normals(depth, intr, device="cuda")
        assert np.allclose(n_cpu, n_gpu, atol=1e-4)
