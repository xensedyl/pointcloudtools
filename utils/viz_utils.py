"""Plotly 3D 可视化辅助工具。

提供功能：
- 通用点云 3D 散点图
- 配准结果双点云对比图（Source / Target）
- 平面拟合结果可视化（点云 + 半透明拟合平面）
- 空间直线拟合结果可视化（点云 + 拟合直线）
- 二次曲面拟合结果可视化（点云 + 半透明拟合曲面）
- 球体拟合结果可视化（点云 + 半透明拟合球面）

所有函数均支持可选降采样（默认不降采样）。
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import plotly.graph_objects as go


DEFAULT_MAX_POINTS: int | None = None
# point size
DEFAULT_MARKER_SIZE = 1.0

_SCENE_BG = "rgb(230,232,236)"

_AXIS_COMMON = {
    "backgroundcolor": _SCENE_BG,
    "showbackground": True,
    "gridcolor": "rgb(205,208,214)",
    "zerolinecolor": "rgb(172,176,184)",
}


def _axis_range(values: np.ndarray) -> list[float]:
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    span = v_max - v_min
    if span < 1e-9:
        pad = max(1e-3, max(abs(v_min), abs(v_max), 1.0) * 0.1)
    else:
        pad = span * 0.08
    return [v_min - pad, v_max + pad]


def _build_scene(points: np.ndarray) -> dict[str, object]:
    if points.shape[0] == 0:
        ranges = [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]
    else:
        ranges = [
            _axis_range(points[:, 0]),
            _axis_range(points[:, 1]),
            _axis_range(points[:, 2]),
        ]

    return {
        "xaxis": {**_AXIS_COMMON, "title": "X", "range": ranges[0]},
        "yaxis": {**_AXIS_COMMON, "title": "Y", "range": ranges[1]},
        "zaxis": {**_AXIS_COMMON, "title": "Z", "range": ranges[2]},
        "aspectmode": "data",
        "bgcolor": _SCENE_BG,
        "camera": {"eye": {"x": 1.35, "y": 1.35, "z": 1.15}},
    }


def _sample_indices(num_points: int, max_points: int | None) -> np.ndarray:
    if max_points is None or max_points <= 0 or num_points <= max_points:
        return np.arange(num_points)

    return np.linspace(0, num_points - 1, max_points, dtype=int)


def _to_rgb_strings(colors: np.ndarray) -> list[str]:
    colors_uint8 = np.clip(colors * 255, 0, 255).astype(np.uint8)
    return [f"rgb({r},{g},{b})" for r, g, b in colors_uint8]


def _extract_points_and_colors(
    point_cloud: o3d.geometry.PointCloud,
    max_points: int | None,
    fallback_color: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(point_cloud.points)
    valid_mask = np.all(np.isfinite(points), axis=1)
    points = points[valid_mask]
    if points.shape[0] == 0:
        empty_points = np.empty((0, 3), dtype=np.float64)
        empty_colors = np.empty((0, 3), dtype=np.float64)
        return empty_points, empty_colors

    sample_idx = _sample_indices(points.shape[0], max_points)
    sampled_points = points[sample_idx]

    if point_cloud.has_colors():
        colors = np.asarray(point_cloud.colors)
        colors = colors[valid_mask]
        sampled_colors = colors[sample_idx]
    else:
        sampled_colors = np.tile(
            np.asarray(fallback_color, dtype=float),
            (sampled_points.shape[0], 1),
        )

    return sampled_points, sampled_colors


def build_point_cloud_figure(
    point_cloud: o3d.geometry.PointCloud,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    sampled_points, sampled_colors = _extract_points_and_colors(
        point_cloud=point_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.5, 0.9),
    )

    fig = go.Figure()

    if sampled_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=sampled_points[:, 0],
                y=sampled_points[:, 1],
                z=sampled_points[:, 2],
                mode="markers",
                marker={
                    "size": DEFAULT_MARKER_SIZE,
                    "opacity": 0.9,
                    "color": _to_rgb_strings(sampled_colors),
                },
                name="Point Cloud",
            )
        )

    scene = _build_scene(sampled_points)

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=scene,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def _auto_normal_scale(points: np.ndarray) -> float:
    if points.shape[0] == 0:
        return 1.0
    extent = np.ptp(points, axis=0)
    diagonal = float(np.linalg.norm(extent))
    return max(diagonal * 0.03, 1e-6)


def build_normal_figure(
    point_cloud: o3d.geometry.PointCloud,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
    max_normals: int = 1500,
    normal_scale: float | None = None,
) -> go.Figure:
    sampled_points, sampled_colors = _extract_points_and_colors(
        point_cloud=point_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.5, 0.9),
    )

    fig = go.Figure()

    if sampled_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=sampled_points[:, 0],
                y=sampled_points[:, 1],
                z=sampled_points[:, 2],
                mode="markers",
                marker={
                    "size": DEFAULT_MARKER_SIZE,
                    "opacity": 0.85,
                    "color": _to_rgb_strings(sampled_colors),
                },
                name="Points",
            )
        )

    scene_points = sampled_points
    if point_cloud.has_normals() and sampled_points.shape[0] > 0:
        points = np.asarray(point_cloud.points)
        normals = np.asarray(point_cloud.normals)
        valid_mask = np.all(np.isfinite(points), axis=1) & np.all(np.isfinite(normals), axis=1)
        points = points[valid_mask]
        normals = normals[valid_mask]

        normal_norms = np.linalg.norm(normals, axis=1)
        valid_normal_mask = normal_norms > 1e-12
        points = points[valid_normal_mask]
        normals = normals[valid_normal_mask]

        if points.shape[0] > 0:
            valid_idx = _sample_indices(points.shape[0], max_normals)
            line_points = points[valid_idx]
            line_normals = normals[valid_idx]
            scale = _auto_normal_scale(points) if normal_scale is None else normal_scale
            endpoints = line_points + line_normals * float(scale)

            x_lines: list[float | None] = []
            y_lines: list[float | None] = []
            z_lines: list[float | None] = []
            for start, end in zip(line_points, endpoints, strict=False):
                x_lines.extend([float(start[0]), float(end[0]), None])
                y_lines.extend([float(start[1]), float(end[1]), None])
                z_lines.extend([float(start[2]), float(end[2]), None])

            fig.add_trace(
                go.Scatter3d(
                    x=x_lines,
                    y=y_lines,
                    z=z_lines,
                    mode="lines",
                    line={"width": 3, "color": "rgb(220,80,60)"},
                    name="Normals",
                )
            )
            scene_points = np.vstack([sampled_points, endpoints])

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_convex_hull_figure(
    source_cloud: o3d.geometry.PointCloud,
    hull_line_set: o3d.geometry.LineSet,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )

    fig = go.Figure()
    if source_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.35, "color": "rgb(170,170,170)"},
                name="Point Cloud",
            )
        )

    line_points = np.asarray(hull_line_set.points, dtype=np.float64)
    line_indices = np.asarray(hull_line_set.lines, dtype=np.int32)
    line_colors = np.asarray(hull_line_set.colors, dtype=np.float64) if hull_line_set.has_colors() else None

    x_lines: list[float | None] = []
    y_lines: list[float | None] = []
    z_lines: list[float | None] = []
    color = "rgb(220,60,60)"
    if line_colors is not None and line_colors.shape[0] > 0:
        rgb = np.clip(line_colors[0] * 255, 0, 255).astype(np.uint8)
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"

    for start_idx, end_idx in line_indices:
        start = line_points[int(start_idx)]
        end = line_points[int(end_idx)]
        x_lines.extend([float(start[0]), float(end[0]), None])
        y_lines.extend([float(start[1]), float(end[1]), None])
        z_lines.extend([float(start[2]), float(end[2]), None])

    if x_lines:
        fig.add_trace(
            go.Scatter3d(
                x=x_lines,
                y=y_lines,
                z=z_lines,
                mode="lines",
                line={"width": 4, "color": color},
                name="Convex Hull",
            )
        )

    scene_points = np.vstack([source_points, line_points]) if line_points.size else source_points
    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_bounding_box_figure(
    source_cloud: o3d.geometry.PointCloud,
    box_line_set: o3d.geometry.LineSet,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )

    fig = go.Figure()
    if source_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.35, "color": "rgb(170,170,170)"},
                name="Point Cloud",
            )
        )

    line_points = np.asarray(box_line_set.points, dtype=np.float64)
    line_indices = np.asarray(box_line_set.lines, dtype=np.int32)
    line_colors = np.asarray(box_line_set.colors, dtype=np.float64) if box_line_set.has_colors() else None

    x_lines: list[float | None] = []
    y_lines: list[float | None] = []
    z_lines: list[float | None] = []
    color = "rgb(220,60,60)"
    if line_colors is not None and line_colors.shape[0] > 0:
        rgb = np.clip(line_colors[0] * 255, 0, 255).astype(np.uint8)
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"

    for start_idx, end_idx in line_indices:
        start = line_points[int(start_idx)]
        end = line_points[int(end_idx)]
        x_lines.extend([float(start[0]), float(end[0]), None])
        y_lines.extend([float(start[1]), float(end[1]), None])
        z_lines.extend([float(start[2]), float(end[2]), None])

    if x_lines:
        fig.add_trace(
            go.Scatter3d(
                x=x_lines,
                y=y_lines,
                z=z_lines,
                mode="lines",
                line={"width": 4, "color": color},
                name="Bounding Box",
            )
        )

    scene_points = np.vstack([source_points, line_points]) if line_points.size else source_points
    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_point_cloud_centroid_figure(
    point_cloud: o3d.geometry.PointCloud,
    centroid: np.ndarray,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    sampled_points, sampled_colors = _extract_points_and_colors(
        point_cloud=point_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.5, 0.9),
    )

    centroid = np.asarray(centroid, dtype=np.float64).reshape(3)

    fig = go.Figure()

    if sampled_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=sampled_points[:, 0],
                y=sampled_points[:, 1],
                z=sampled_points[:, 2],
                mode="markers",
                marker={
                    "size": DEFAULT_MARKER_SIZE,
                    "opacity": 0.85,
                    "color": _to_rgb_strings(sampled_colors),
                },
                name="Point Cloud",
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[float(centroid[0])],
            y=[float(centroid[1])],
            z=[float(centroid[2])],
            mode="markers",
            marker={
                "size": 6,
                "opacity": 1.0,
                "color": "rgb(220,60,60)",
                "symbol": "diamond",
            },
            name="Centroid",
        )
    )

    scene_points = centroid.reshape(1, 3)
    if sampled_points.shape[0] > 0:
        scene_points = np.vstack([sampled_points, scene_points])

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def _line_set_trace(
    line_set: o3d.geometry.LineSet,
    *,
    name: str,
    fallback_color: str,
    width: int = 4,
) -> tuple[go.Scatter3d | None, np.ndarray]:
    line_points = np.asarray(line_set.points, dtype=np.float64)
    line_indices = np.asarray(line_set.lines, dtype=np.int32)
    if line_points.size == 0 or line_indices.size == 0:
        return None, line_points

    line_colors = np.asarray(line_set.colors, dtype=np.float64) if line_set.has_colors() else None
    color = fallback_color
    if line_colors is not None and line_colors.shape[0] > 0:
        rgb = np.clip(line_colors[0] * 255, 0, 255).astype(np.uint8)
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"

    x_lines: list[float | None] = []
    y_lines: list[float | None] = []
    z_lines: list[float | None] = []
    for start_idx, end_idx in line_indices:
        start = line_points[int(start_idx)]
        end = line_points[int(end_idx)]
        x_lines.extend([float(start[0]), float(end[0]), None])
        y_lines.extend([float(start[1]), float(end[1]), None])
        z_lines.extend([float(start[2]), float(end[2]), None])

    if not x_lines:
        return None, line_points

    return (
        go.Scatter3d(
            x=x_lines,
            y=y_lines,
            z=z_lines,
            mode="lines",
            line={"width": width, "color": color},
            name=name,
        ),
        line_points,
    )


def build_plane_bounding_boxes_figure(
    source_cloud: o3d.geometry.PointCloud,
    plane_cloud: o3d.geometry.PointCloud,
    aabb_line_set: o3d.geometry.LineSet,
    obb_line_set: o3d.geometry.LineSet,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )
    plane_points, _ = _extract_points_and_colors(
        point_cloud=plane_cloud,
        max_points=max_points,
        fallback_color=(1.0, 0.0, 0.0),
    )

    fig = go.Figure()
    if source_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.22, "color": "rgb(170,170,170)"},
                name="All Points",
            )
        )
    if plane_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=plane_points[:, 0],
                y=plane_points[:, 1],
                z=plane_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.88, "color": "rgb(230,50,50)"},
                name="Plane Inliers",
            )
        )

    scene_parts = [points for points in (source_points, plane_points) if points.size]
    aabb_trace, aabb_points = _line_set_trace(
        aabb_line_set,
        name="AABB",
        fallback_color="rgb(20,170,70)",
        width=5,
    )
    obb_trace, obb_points = _line_set_trace(
        obb_line_set,
        name="OBB",
        fallback_color="rgb(40,85,230)",
        width=5,
    )
    if aabb_trace is not None:
        fig.add_trace(aabb_trace)
    if obb_trace is not None:
        fig.add_trace(obb_trace)
    if aabb_points.size:
        scene_parts.append(aabb_points)
    if obb_points.size:
        scene_parts.append(obb_points)

    scene_points = np.vstack(scene_parts) if scene_parts else np.empty((0, 3), dtype=float)
    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def _auto_keypoint_sphere_radius(
    points: np.ndarray,
) -> float:
    if points.shape[0] == 0:
        return 1.0
    extent = np.ptp(points, axis=0)
    diagonal = float(np.linalg.norm(extent))
    return max(diagonal * 0.008, 1e-6)


def build_mesh_keypoints_figure(
    mesh: o3d.geometry.TriangleMesh,
    keypoint_cloud: o3d.geometry.PointCloud,
    title: str,
    sphere_radius: float | None = None,
) -> go.Figure:
    mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_triangles = np.asarray(mesh.triangles, dtype=np.int32)
    if mesh_vertices.shape[0] == 0 or mesh_triangles.shape[0] == 0:
        raise ValueError("Mesh is empty.")

    fig = go.Figure()

    fig.add_trace(
        go.Mesh3d(
            x=mesh_vertices[:, 0],
            y=mesh_vertices[:, 1],
            z=mesh_vertices[:, 2],
            i=mesh_triangles[:, 0],
            j=mesh_triangles[:, 1],
            k=mesh_triangles[:, 2],
            color="rgb(150,150,150)",
            opacity=0.55,
            flatshading=False,
            name="Mesh",
        )
    )

    keypoints = np.asarray(keypoint_cloud.points, dtype=np.float64)
    scene_points = mesh_vertices
    if keypoints.shape[0] > 0:
        radius = _auto_keypoint_sphere_radius(mesh_vertices) if sphere_radius is None else float(sphere_radius)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=8)
        sphere.compute_vertex_normals()

        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        is_: list[int] = []
        js: list[int] = []
        ks: list[int] = []
        vertex_offset = 0
        sphere_vertices = np.asarray(sphere.vertices, dtype=np.float64)
        sphere_triangles = np.asarray(sphere.triangles, dtype=np.int32)

        for keypoint in keypoints:
            translated = sphere_vertices + keypoint
            xs.extend(translated[:, 0].tolist())
            ys.extend(translated[:, 1].tolist())
            zs.extend(translated[:, 2].tolist())
            is_.extend((sphere_triangles[:, 0] + vertex_offset).tolist())
            js.extend((sphere_triangles[:, 1] + vertex_offset).tolist())
            ks.extend((sphere_triangles[:, 2] + vertex_offset).tolist())
            vertex_offset += sphere_vertices.shape[0]

        fig.add_trace(
            go.Mesh3d(
                x=xs,
                y=ys,
                z=zs,
                i=is_,
                j=js,
                k=ks,
                color="rgb(220,40,40)",
                opacity=0.95,
                flatshading=False,
                name="ISS Keypoints",
            )
        )
        scene_points = np.vstack([mesh_vertices, keypoints])

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_registration_figure(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source,
        max_points=max_points,
        fallback_color=(0.0, 0.45, 0.9),
    )
    target_points, _ = _extract_points_and_colors(
        point_cloud=target,
        max_points=max_points,
        fallback_color=(0.95, 0.2, 0.2),
    )

    scene_points = np.vstack([source_points, target_points]) if target_points.size else source_points

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.85, "color": "rgb(52,114,235)"},
                name="Source",
            ),
            go.Scatter3d(
                x=target_points[:, 0],
                y=target_points[:, 1],
                z=target_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.85, "color": "rgb(227,78,78)"},
                name="Target",
            ),
        ]
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_registration_correspondence_figure(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
    max_correspondences: int = 500,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source,
        max_points=max_points,
        fallback_color=(0.0, 0.45, 0.9),
    )
    target_points, _ = _extract_points_and_colors(
        point_cloud=target,
        max_points=max_points,
        fallback_color=(0.95, 0.2, 0.2),
    )

    fig = go.Figure()
    if source_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.85, "color": "rgb(52,114,235)"},
                name="Source",
            )
        )
    if target_points.shape[0] > 0:
        fig.add_trace(
            go.Scatter3d(
                x=target_points[:, 0],
                y=target_points[:, 1],
                z=target_points[:, 2],
                mode="markers",
                marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.85, "color": "rgb(227,78,78)"},
                name="Target",
            )
        )

    line_scene_points = []
    if source_points.shape[0] > 0 and target_points.shape[0] > 0 and max_correspondences > 0:
        source_cloud = o3d.geometry.PointCloud()
        source_cloud.points = o3d.utility.Vector3dVector(source_points)
        kdtree = o3d.geometry.KDTreeFlann(source_cloud)
        target_indices = _sample_indices(target_points.shape[0], int(max_correspondences))

        x_lines: list[float | None] = []
        y_lines: list[float | None] = []
        z_lines: list[float | None] = []
        for target_idx in target_indices:
            _, nn_indices, _ = kdtree.search_knn_vector_3d(target_points[target_idx], 1)
            if not nn_indices:
                continue
            start = source_points[int(nn_indices[0])]
            end = target_points[int(target_idx)]
            x_lines.extend([float(start[0]), float(end[0]), None])
            y_lines.extend([float(start[1]), float(end[1]), None])
            z_lines.extend([float(start[2]), float(end[2]), None])
            line_scene_points.extend([start, end])

        if x_lines:
            fig.add_trace(
                go.Scatter3d(
                    x=x_lines,
                    y=y_lines,
                    z=z_lines,
                    mode="lines",
                    line={"width": 2, "color": "rgb(220,38,38)"},
                    name="Correspondences",
                )
            )

    scene_points = np.vstack([source_points, target_points]) if target_points.size else source_points
    if line_scene_points:
        scene_points = np.vstack([scene_points, np.asarray(line_scene_points, dtype=np.float64)])

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def build_plane_fit_figure(
    source_cloud: o3d.geometry.PointCloud,
    inlier_cloud: o3d.geometry.PointCloud,
    plane_model: np.ndarray,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.7, 0.7, 0.7),
    )
    inlier_points, _ = _extract_points_and_colors(
        point_cloud=inlier_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.85, 0.2),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=source_points[:, 0],
            y=source_points[:, 1],
            z=source_points[:, 2],
            mode="markers",
            marker={"size": max(1.0, DEFAULT_MARKER_SIZE - 0.2), "opacity": 0.35, "color": "rgb(160,160,160)"},
            name="All Points",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inlier_points[:, 0],
            y=inlier_points[:, 1],
            z=inlier_points[:, 2],
            mode="markers",
            marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.9, "color": "rgb(55,200,85)"},
            name="Plane Inliers",
        )
    )

    if inlier_points.shape[0] >= 3:
        a, b, c, d = plane_model.tolist()
        x_min, x_max = float(inlier_points[:, 0].min()), float(inlier_points[:, 0].max())
        y_min, y_max = float(inlier_points[:, 1].min()), float(inlier_points[:, 1].max())
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 20),
            np.linspace(y_min, y_max, 20),
        )
        if abs(c) > 1e-9:
            zz = (-d - a * xx - b * yy) / c
            fig.add_trace(
                go.Surface(
                    x=xx,
                    y=yy,
                    z=zz,
                    colorscale=[[0, "rgba(60,200,120,0.3)"], [1, "rgba(60,200,120,0.3)"]],
                    showscale=False,
                    opacity=0.35,
                    name="Plane",
                )
            )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(source_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def build_sphere_fit_figure(
    source_cloud: o3d.geometry.PointCloud,
    inlier_cloud: o3d.geometry.PointCloud,
    center: np.ndarray,
    radius: float,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )
    inlier_points, _ = _extract_points_and_colors(
        point_cloud=inlier_cloud,
        max_points=max_points,
        fallback_color=(0.2, 0.45, 0.95),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=source_points[:, 0],
            y=source_points[:, 1],
            z=source_points[:, 2],
            mode="markers",
            marker={"size": max(1.0, DEFAULT_MARKER_SIZE - 0.2), "opacity": 0.35, "color": "rgb(170,170,170)"},
            name="All Points",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inlier_points[:, 0],
            y=inlier_points[:, 1],
            z=inlier_points[:, 2],
            mode="markers",
            marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.9, "color": "rgb(55,120,235)"},
            name="Sphere Inliers",
        )
    )

    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 30)
    uu, vv = np.meshgrid(u, v)
    xs = center[0] + radius * np.cos(uu) * np.sin(vv)
    ys = center[1] + radius * np.sin(uu) * np.sin(vv)
    zs = center[2] + radius * np.cos(vv)

    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            colorscale=[[0, "rgba(65,130,245,0.3)"], [1, "rgba(65,130,245,0.3)"]],
            showscale=False,
            opacity=0.3,
            name="Sphere",
        )
    )
    sphere_points = np.column_stack([xs.reshape(-1), ys.reshape(-1), zs.reshape(-1)])
    scene_points = (
        np.vstack([source_points, sphere_points])
        if source_points.shape[0] > 0
        else sphere_points
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def build_circle3d_fit_figure(
    source_cloud: o3d.geometry.PointCloud,
    inlier_cloud: o3d.geometry.PointCloud,
    center: np.ndarray,
    radius: float,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )
    inlier_points, _ = _extract_points_and_colors(
        point_cloud=inlier_cloud,
        max_points=max_points,
        fallback_color=(0.95, 0.2, 0.2),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=source_points[:, 0],
            y=source_points[:, 1],
            z=source_points[:, 2],
            mode="markers",
            marker={"size": max(1.0, DEFAULT_MARKER_SIZE - 0.2), "opacity": 0.35, "color": "rgb(170,170,170)"},
            name="All Points",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inlier_points[:, 0],
            y=inlier_points[:, 1],
            z=inlier_points[:, 2],
            mode="markers",
            marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.9, "color": "rgb(220,60,60)"},
            name="Circle Inliers",
        )
    )

    center = np.asarray(center, dtype=np.float64)
    radius = float(radius)
    basis_u = np.asarray(basis_u, dtype=np.float64)
    basis_v = np.asarray(basis_v, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    circle_points = (
        center.reshape(1, 3)
        + radius * np.cos(theta).reshape(-1, 1) * basis_u.reshape(1, 3)
        + radius * np.sin(theta).reshape(-1, 1) * basis_v.reshape(1, 3)
    )
    fig.add_trace(
        go.Scatter3d(
            x=circle_points[:, 0],
            y=circle_points[:, 1],
            z=circle_points[:, 2],
            mode="lines",
            line={"width": 8, "color": "rgb(45,120,235)"},
            name="Fitted Circle",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[float(center[0])],
            y=[float(center[1])],
            z=[float(center[2])],
            mode="markers",
            marker={"size": 6, "color": "rgb(40,180,90)", "symbol": "diamond"},
            name="Center",
        )
    )

    scene_points = (
        np.vstack([source_points, circle_points, center.reshape(1, 3)])
        if source_points.shape[0] > 0
        else np.vstack([circle_points, center.reshape(1, 3)])
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def build_quadric_surface_fit_figure(
    source_cloud: o3d.geometry.PointCloud,
    inlier_cloud: o3d.geometry.PointCloud,
    coefficients: np.ndarray,
    title: str,
    dependent_axis: str = "z",
    grid_resolution: int = 50,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )
    inlier_points, _ = _extract_points_and_colors(
        point_cloud=inlier_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.65, 0.95),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=source_points[:, 0],
            y=source_points[:, 1],
            z=source_points[:, 2],
            mode="markers",
            marker={"size": max(1.0, DEFAULT_MARKER_SIZE - 0.2), "opacity": 0.3, "color": "rgb(170,170,170)"},
            name="All Points",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inlier_points[:, 0],
            y=inlier_points[:, 1],
            z=inlier_points[:, 2],
            mode="markers",
            marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.9, "color": "rgb(45,150,230)"},
            name="Quadric Inliers",
        )
    )

    if inlier_points.shape[0] >= 6:
        a, b, c, d, e, f = np.asarray(coefficients, dtype=np.float64).tolist()
        axis = str(dependent_axis).lower()
        if axis == "x":
            dep_idx, u_idx, v_idx = 0, 1, 2
        elif axis == "y":
            dep_idx, u_idx, v_idx = 1, 0, 2
        else:
            dep_idx, u_idx, v_idx = 2, 0, 1

        u_min, u_max = float(inlier_points[:, u_idx].min()), float(inlier_points[:, u_idx].max())
        v_min, v_max = float(inlier_points[:, v_idx].min()), float(inlier_points[:, v_idx].max())
        resolution = int(np.clip(grid_resolution, 10, 200))
        uu, vv = np.meshgrid(
            np.linspace(u_min, u_max, resolution),
            np.linspace(v_min, v_max, resolution),
        )
        fitted = a * uu**2 + b * uu * vv + c * vv**2 + d * uu + e * vv + f
        grids = [None, None, None]
        grids[dep_idx] = fitted
        grids[u_idx] = uu
        grids[v_idx] = vv
        xx, yy, zz = grids
        fig.add_trace(
            go.Surface(
                x=xx,
                y=yy,
                z=zz,
                colorscale="Viridis",
                showscale=False,
                opacity=0.38,
                name="Quadric Surface",
            )
        )
        scene_points = np.vstack([source_points, np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])])
    else:
        scene_points = source_points

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(scene_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def build_line_fit_figure(
    source_cloud: o3d.geometry.PointCloud,
    inlier_cloud: o3d.geometry.PointCloud,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    title: str,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> go.Figure:
    source_points, _ = _extract_points_and_colors(
        point_cloud=source_cloud,
        max_points=max_points,
        fallback_color=(0.72, 0.72, 0.72),
    )
    inlier_points, _ = _extract_points_and_colors(
        point_cloud=inlier_cloud,
        max_points=max_points,
        fallback_color=(0.95, 0.2, 0.2),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=source_points[:, 0],
            y=source_points[:, 1],
            z=source_points[:, 2],
            mode="markers",
            marker={"size": max(1.0, DEFAULT_MARKER_SIZE - 0.2), "opacity": 0.35, "color": "rgb(170,170,170)"},
            name="All Points",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inlier_points[:, 0],
            y=inlier_points[:, 1],
            z=inlier_points[:, 2],
            mode="markers",
            marker={"size": DEFAULT_MARKER_SIZE, "opacity": 0.9, "color": "rgb(220,60,60)"},
            name="Line Inliers",
        )
    )

    if source_points.shape[0] > 0:
        bounds_min = np.min(source_points, axis=0)
        bounds_max = np.max(source_points, axis=0)
        line_extent = float(np.linalg.norm(bounds_max - bounds_min))
        line_extent = max(line_extent, 1.0)
        start = point_on_line - direction * line_extent
        end = point_on_line + direction * line_extent
        fig.add_trace(
            go.Scatter3d(
                x=[float(start[0]), float(end[0])],
                y=[float(start[1]), float(end[1])],
                z=[float(start[2]), float(end[2])],
                mode="lines",
                line={"width": 8, "color": "rgb(255,120,40)"},
                name="Fitted Line",
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene=_build_scene(source_points),
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig
