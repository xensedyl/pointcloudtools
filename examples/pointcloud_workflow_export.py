from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

# 允许从任意目录（例如 examples/）直接运行本脚本：把项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils import (
    apply_axis_aligned_crop,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_global_registration,
    run_icp_registration,
    run_kmeans_clustering,
    run_plane_segmentation,
    run_surface_curvature,
    run_sphere_segmentation,
    segment_by_curvature_range,
)


def _select_non_noise(point_cloud: o3d.geometry.PointCloud, labels: np.ndarray) -> o3d.geometry.PointCloud:
    selected_indices = np.flatnonzero(labels >= 0).astype(np.int32)
    if selected_indices.size == 0:
        raise ValueError("No non-noise cluster points selected.")
    return point_cloud.select_by_index(selected_indices.tolist())


def run_pipeline(
    source_path: str,
    output_path: str,
    target_path: str | None = None,
    registration_output_path: str | None = None,
) -> None:
    source = o3d.io.read_point_cloud(source_path)
    if source.is_empty():
        raise ValueError(f"Source point cloud is empty: {source_path}")

    current = source
    registration_result = None
    # Step 1: 平面拟合（更新为平面内点）
    _plane_result = run_plane_segmentation(current, distance_threshold=10.0, ransac_n=3, num_iterations=1000)
    current = _plane_result.inlier_cloud

    # Step 2: 体素下采样
    current = apply_voxel_downsample(current, voxel_size=10.0)

    # Step 3: 曲率范围分割
    _curvature_result = run_surface_curvature(current, radius=50.0, min_neighbors=6)
    _curv_segment = segment_by_curvature_range(point_cloud=current, curvature=_curvature_result.curvature, lower_threshold=0.00658464062, upper_threshold=0.014503551592562608)
    current = _curv_segment.selected_cloud


    # Export processed current point cloud
    out_parent = Path(output_path).parent
    if str(out_parent) not in {"", "."}:
        out_parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(output_path, current)
    if not ok:
        raise RuntimeError(f"Failed to write processed cloud to: {output_path}")

    # Optional export for registration result
    if registration_output_path and registration_result is not None:
        reg_parent = Path(registration_output_path).parent
        if str(reg_parent) not in {"", "."}:
            reg_parent.mkdir(parents=True, exist_ok=True)
        ok_reg = o3d.io.write_point_cloud(registration_output_path, registration_result.transformed_source)
        if not ok_reg:
            raise RuntimeError(
                f"Failed to write registration cloud to: {registration_output_path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay point cloud workflow exported from Streamlit UI.")
    parser.add_argument("--source", required=True, help="Input source point cloud path.")
    parser.add_argument("--output", required=True, help="Output path for processed source cloud.")
    parser.add_argument("--target", default=None, help="Input target point cloud path for registration.")
    parser.add_argument(
        "--registration-output",
        default=None,
        help="Output path for registered source cloud (when registration steps exist).",
    )
    args = parser.parse_args()

    run_pipeline(
        source_path=args.source,
        output_path=args.output,
        target_path=args.target,
        registration_output_path=args.registration_output,
    )


if __name__ == "__main__":
    main()
