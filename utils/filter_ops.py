"""点云滤波、裁剪与下采样操作。

提供功能：
- 离群点移除：统计滤波（Statistical）、半径滤波（Radius）
- 直通滤波：按单轴范围裁剪（PassThrough）
- 轴对齐包围盒裁剪（Axis-Aligned Crop）
- 下采样：体素下采样（Voxel）、均匀下采样（Uniform）、随机下采样（Random）
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import open3d as o3d


def _ensure_non_empty(point_cloud: o3d.geometry.PointCloud) -> None:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")


# ---------------------------------------------------------------------------
# Outlier removal
# ---------------------------------------------------------------------------

def apply_statistical_filter(
    point_cloud: o3d.geometry.PointCloud,
    nb_neighbors: int,
    std_ratio: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if nb_neighbors < 1:
        raise ValueError("nb_neighbors must be >= 1")
    if std_ratio <= 0:
        raise ValueError("std_ratio must be > 0")

    filtered, _ = point_cloud.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    return filtered


def apply_radius_filter(
    point_cloud: o3d.geometry.PointCloud,
    nb_points: int,
    radius: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if nb_points < 1:
        raise ValueError("nb_points must be >= 1")
    if radius <= 0:
        raise ValueError("radius must be > 0")

    filtered, _ = point_cloud.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return filtered


def apply_pass_through_filter(
    point_cloud: o3d.geometry.PointCloud,
    axis: Literal["x", "y", "z"],
    min_value: float,
    max_value: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if min_value >= max_value:
        raise ValueError("min_value must be smaller than max_value")

    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_index = axis_map[axis]

    points = np.asarray(point_cloud.points)
    mask = (points[:, axis_index] >= min_value) & (points[:, axis_index] <= max_value)
    selected_indices = np.flatnonzero(mask)

    if selected_indices.size == 0:
        raise ValueError("PassThrough result is empty. Please relax the range.")

    return point_cloud.select_by_index(selected_indices.tolist())


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def apply_axis_aligned_crop(
    point_cloud: o3d.geometry.PointCloud,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)

    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max")
    if y_min >= y_max:
        raise ValueError("y_min must be smaller than y_max")
    if z_min >= z_max:
        raise ValueError("z_min must be smaller than z_max")

    points = np.asarray(point_cloud.points)
    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
        & (points[:, 2] >= z_min)
        & (points[:, 2] <= z_max)
    )
    selected_indices = np.flatnonzero(mask)

    if selected_indices.size == 0:
        raise ValueError("Cropping result is empty. Please relax the bounds.")

    return point_cloud.select_by_index(selected_indices.tolist())


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------

def apply_voxel_downsample(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")

    downsampled = point_cloud.voxel_down_sample(voxel_size=voxel_size)
    if downsampled.is_empty():
        raise ValueError("Voxel downsampling produced an empty cloud. Reduce voxel size.")

    return downsampled


def apply_uniform_downsample(
    point_cloud: o3d.geometry.PointCloud,
    every_k_points: int,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if every_k_points < 1:
        raise ValueError("every_k_points must be >= 1")

    downsampled = point_cloud.uniform_down_sample(every_k_points=every_k_points)
    if downsampled.is_empty():
        raise ValueError("Uniform downsampling produced an empty cloud. Reduce k.")

    return downsampled


def apply_random_downsample(
    point_cloud: o3d.geometry.PointCloud,
    sampling_ratio: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if not (0 < sampling_ratio <= 1):
        raise ValueError("sampling_ratio must be in (0, 1]")

    downsampled = point_cloud.random_down_sample(sampling_ratio=sampling_ratio)
    if downsampled.is_empty():
        raise ValueError("Random downsampling produced an empty cloud. Increase ratio.")

    return downsampled
