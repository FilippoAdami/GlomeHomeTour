"""Prepare a local diagnostic viewer for scan-1 Phase-2 recovery inputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "backend" / "01_poses_refinment"))
from step_depth import _FLIP_YZ, _image_files
from depth_priors import DepthPriorEstimator
from frame_recovery_order import natural_image_key
from scipy.spatial.transform import Rotation


COLORS = [(0.95, 0.35, 0.25), (0.25, 0.8, 0.95), (0.95, 0.75, 0.2),
          (0.65, 0.45, 0.95), (0.35, 0.9, 0.5), (0.95, 0.45, 0.75), (0.65, 0.8, 0.35)]


def write_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    header = ("ply\nformat ascii 1.0\n" f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    colors = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    rows = np.column_stack((xyz.astype(np.float32), colors))
    with path.open("w", encoding="ascii") as stream:
        stream.write(header)
        np.savetxt(stream, rows, fmt=["%.5f", "%.5f", "%.5f", "%d", "%d", "%d"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    depth_dir = workspace / "depth"
    sequence = sorted(_image_files(workspace / "images"), key=lambda p: natural_image_key(p.name))
    names = [p.name for p in sequence]
    source_file = workspace / "source_transforms.json"
    source = json.loads(source_file.read_text())
    source_poses = {Path(row["file_path"]).name:
                    np.asarray(row["transform_matrix"], dtype=np.float64) @ _FLIP_YZ
                    for row in source["frames"]}
    with np.load(depth_dir / "poses_da3.npz") as data:
        registered = [str(x) for x in data["names"]]
        registered_c2w = {n: np.linalg.inv(p) for n, p in zip(registered, data["w2c"])}
        K = np.asarray(data["K"][0], dtype=np.float64)
    alignment = json.loads((depth_dir / "depth_alignment.json").read_text())
    rejected = set(alignment.get("depth_rejected", []))
    anchors = set(registered) - rejected
    refs = []
    for name in anchors:
        path = depth_dir / "depth_maps" / f"{Path(name).stem}.npy"
        if path.is_file():
            refs.append(name)
    positions = {name: index for index, name in enumerate(names)}
    preview_frames = [
        (name, "COLMAP registered; Phase-2 depth rejected")
        for name in names if name in registered and name in rejected
    ] + [
        (name, "COLMAP unregistered; approximate ARCore pose")
        for name in names if name not in registered
    ]
    if not preview_frames:
        raise RuntimeError("No excluded frames were found")

    output = depth_dir / "recovery_inspector"
    output.mkdir(parents=True, exist_ok=True)
    estimator = None
    frames = []
    for index, (name, status) in enumerate(preview_frames):
        close = sorted(anchors, key=lambda n: abs(positions[n] - positions[name]))[:4]
        if len(close) != 4 or (name not in registered and name not in source_poses):
            raise RuntimeError(f"Cannot make a four-anchor preview for {name}")
        scale = 1.0
        if name in registered:
            pose = registered_c2w[name]
        else:
            source_centers = np.stack([source_poses[n][:3, 3] for n in close])
            target_centers = np.stack([registered_c2w[n][:3, 3] for n in close])
            delta_rotations = np.stack([
                registered_c2w[n][:3, :3] @ source_poses[n][:3, :3].T for n in close
            ])
            delta_rotation = Rotation.from_matrix(delta_rotations).mean().as_matrix()
            source_distances = np.linalg.norm(
                source_centers[:, None] - source_centers[None, :], axis=-1)
            target_distances = np.linalg.norm(
                target_centers[:, None] - target_centers[None, :], axis=-1)
            usable = source_distances > 1e-5
            scales = target_distances[usable] / source_distances[usable]
            scale = float(np.median(scales)) if len(scales) else 1.0
            translations = target_centers - scale * (source_centers @ delta_rotation.T)
            translation = np.median(translations, axis=0)
            pose = source_poses[name].copy()
            pose[:3, :3] = delta_rotation @ pose[:3, :3]
            pose[:3, 3] = scale * (delta_rotation @ pose[:3, 3]) + translation
        image_paths = [workspace / "images" / n for n in [name, *close]]
        color = COLORS[index % len(COLORS)]
        cloud_name = f"{Path(name).stem}.ply"
        if not (output / cloud_name).is_file():
            if estimator is None:
                estimator = DepthPriorEstimator(device=args.device, process_res=756)
            prediction = estimator.da3_model.inference(
                [str(path) for path in image_paths], intrinsics=np.repeat(K[None], 5, axis=0),
                process_res=756, process_res_method="upper_bound_resize", export_format="mini_npz",
            )
            depth = np.asarray(prediction.depth[0], dtype=np.float32)
            with Image.open(workspace / "images" / name) as image:
                width, height = image.size
            if depth.shape != (height, width):
                depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
            k = K.copy()
            k[0, :] *= width / depth.shape[1]
            k[1, :] *= height / depth.shape[0]
            stride = 12
            v, u = np.mgrid[stride // 2:height:stride, stride // 2:width:stride]
            z = depth[v, u]
            valid = np.isfinite(z) & (z > 0)
            z, u, v = z[valid], u[valid], v[valid]
            camera_points = np.column_stack(((u-k[0, 2])*z/k[0, 0],
                                             (v-k[1, 2])*z/k[1, 1], z))
            points = camera_points @ pose[:3, :3].T + pose[:3, 3]
            write_points_ply(output / cloud_name, points,
                             np.repeat([color], len(points), axis=0))
        frames.append({
            "image_name": name, "pose": pose.reshape(-1).tolist(),
            "sequence_index": positions[name],
            "anchor_count": len(close), "anchors": close,
            "pose_scale": scale,
            "color": [round(c, 3) for c in color], "cloud": cloud_name,
            "alignment": "raw DA3 depth; inspect relative to registered cloud",
            "status": status,
        })
        print(f"Prepared {name} using anchors {', '.join(close)}")
    accepted_cameras = [{
        "image_name": name, "sequence_index": positions[name],
        "pose": registered_c2w[name].reshape(-1).tolist(),
    } for name in names if name in anchors]
    (output / "data.json").write_text(json.dumps({
        "scan": workspace.name, "registered_count": len(registered),
        "accepted_cameras": accepted_cameras, "frames": frames,
    }, indent=2))
    if estimator is not None:
        del estimator
    print(f"Viewer data: {output}")


if __name__ == "__main__":
    main()
