from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import open3d as o3d

SUPPORTED_EXTENSIONS = {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts"}


def _validate_file_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        joined = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format: {suffix}. Supported formats: {joined}")


def clone_point_cloud(point_cloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Return a deep copy of a point cloud."""
    return o3d.geometry.PointCloud(point_cloud)


def load_point_cloud_from_upload(file_bytes: bytes, filename: str) -> o3d.geometry.PointCloud:
    """Load uploaded point cloud bytes into Open3D point cloud."""
    _validate_file_extension(filename)
    suffix = Path(filename).suffix.lower()

    with NamedTemporaryFile(suffix=suffix, delete=True) as temp:
        temp.write(file_bytes)
        temp.flush()
        point_cloud = o3d.io.read_point_cloud(temp.name)

    if point_cloud.is_empty():
        raise ValueError("Loaded point cloud is empty. Please check your input file.")

    return point_cloud


def point_cloud_to_bytes(
    point_cloud: o3d.geometry.PointCloud,
    file_extension: str,
    write_ascii: bool = False,
) -> bytes:
    """Serialize point cloud to bytes using Open3D writer."""
    extension = file_extension.lower()
    if not extension.startswith("."):
        extension = f".{extension}"

    with NamedTemporaryFile(suffix=extension, delete=True) as temp:
        success = o3d.io.write_point_cloud(temp.name, point_cloud, write_ascii=write_ascii)
        if not success:
            raise ValueError(f"Failed to export point cloud as {extension}")
        temp.seek(0)
        return temp.read()
