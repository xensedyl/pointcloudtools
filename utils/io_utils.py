"""点云文件读写与序列化工具。

提供功能：
- 从上传的文件字节流加载 Open3D 点云对象（支持 .ply/.pcd/.xyz/.xyzn/.xyzrgb/.pts/.txt）
- 将点云序列化为指定格式的字节流，用于下载导出
- 将多个点云分别序列化并打包为 zip 字节流
- 点云深拷贝
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import open3d as o3d

SUPPORTED_EXTENSIONS = {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts", ".txt"}
MESH_EXTENSIONS = {".ply", ".obj", ".stl", ".off", ".gltf", ".glb"}


def _validate_file_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        joined = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format: {suffix}. Supported formats: {joined}")


def clone_point_cloud(point_cloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Return a deep copy of a point cloud."""
    return o3d.geometry.PointCloud(point_cloud)


def clone_triangle_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Return a deep copy of a triangle mesh."""
    return o3d.geometry.TriangleMesh(mesh)


def _load_txt_point_cloud(file_bytes: bytes) -> o3d.geometry.PointCloud:
    """Parse a .txt point cloud file.

    Supports the following per-line column layouts (space/tab/comma separated):
        3 columns: x y z
        4 columns: x y z intensity  (intensity ignored)
        6 columns: x y z r g b  OR  x y z nx ny nz
        7 columns: x y z r g b intensity  (intensity ignored)
        9 columns: x y z nx ny nz r g b

    RGB values > 1 are assumed to be in 0-255 range and normalised to 0-1.
    If 6 columns are given they are treated as RGB when any value > 1,
    otherwise as normals.
    """
    text = file_bytes.decode("utf-8-sig")
    rows: list[list[float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = line.replace(",", " ").split()
        try:
            rows.append([float(v) for v in parts])
        except ValueError:
            continue

    if not rows:
        raise ValueError("TXT file contains no valid point data.")

    cols = len(rows[0])
    data = np.array([r for r in rows if len(r) == cols], dtype=np.float64)
    if data.shape[0] == 0:
        raise ValueError("TXT file contains no valid point data.")

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(data[:, :3])

    if cols == 6:
        block = data[:, 3:6]
        if np.any(block > 1.0):
            pc.colors = o3d.utility.Vector3dVector(block / 255.0)
        else:
            pc.normals = o3d.utility.Vector3dVector(block)
    elif cols in (7,):
        rgb = data[:, 3:6]
        if np.any(rgb > 1.0):
            rgb = rgb / 255.0
        pc.colors = o3d.utility.Vector3dVector(rgb)
    elif cols >= 9:
        pc.normals = o3d.utility.Vector3dVector(data[:, 3:6])
        rgb = data[:, 6:9]
        if np.any(rgb > 1.0):
            rgb = rgb / 255.0
        pc.colors = o3d.utility.Vector3dVector(rgb)

    return pc


def load_point_cloud_from_upload(file_bytes: bytes, filename: str) -> o3d.geometry.PointCloud:
    """Load uploaded point cloud bytes into Open3D point cloud."""
    _validate_file_extension(filename)
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        point_cloud = _load_txt_point_cloud(file_bytes)
    else:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / f"upload{suffix}"
            temp_path.write_bytes(file_bytes)
            point_cloud = o3d.io.read_point_cloud(str(temp_path))

    if point_cloud.is_empty():
        raise ValueError("Loaded point cloud is empty. Please check your input file.")

    return point_cloud


def load_triangle_mesh_from_upload(
    file_bytes: bytes,
    filename: str,
) -> o3d.geometry.TriangleMesh | None:
    """Load uploaded mesh bytes into Open3D triangle mesh when triangles exist."""
    suffix = Path(filename).suffix.lower()
    if suffix not in MESH_EXTENSIONS:
        return None

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / f"upload{suffix}"
        temp_path.write_bytes(file_bytes)
        mesh = o3d.io.read_triangle_mesh(str(temp_path))

    if mesh.is_empty():
        return None
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return None
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def point_cloud_to_bytes(
    point_cloud: o3d.geometry.PointCloud,
    file_extension: str,
    write_ascii: bool = False,
) -> bytes:
    """Serialize point cloud to bytes using Open3D writer."""
    extension = file_extension.lower()
    if not extension.startswith("."):
        extension = f".{extension}"

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / f"export{extension}"
        success = o3d.io.write_point_cloud(
            str(temp_path),
            point_cloud,
            write_ascii=write_ascii,
        )
        if not success:
            raise ValueError(f"Failed to export point cloud as {extension}")
        return temp_path.read_bytes()


def point_clouds_to_zip_bytes(
    point_clouds: list[tuple[str, o3d.geometry.PointCloud]],
    file_extension: str,
    write_ascii: bool = False,
) -> bytes:
    """Serialize multiple point clouds and package them into a zip archive."""
    if not point_clouds:
        raise ValueError("No point clouds to export.")

    extension = file_extension.lower()
    if not extension.startswith("."):
        extension = f".{extension}"

    buffer = BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED) as zf:
        for filename, point_cloud in point_clouds:
            safe_name = Path(filename).stem or "point_cloud"
            data = point_cloud_to_bytes(
                point_cloud=point_cloud,
                file_extension=extension,
                write_ascii=write_ascii,
            )
            zf.writestr(f"{safe_name}{extension}", data)
    return buffer.getvalue()
