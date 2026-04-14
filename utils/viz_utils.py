from __future__ import annotations

import numpy as np
import open3d as o3d
import plotly.graph_objects as go


DEFAULT_MAX_POINTS = 35_000


def _sample_indices(num_points: int, max_points: int) -> np.ndarray:
    if num_points <= max_points:
        return np.arange(num_points)

    return np.linspace(0, num_points - 1, max_points, dtype=int)


def _to_rgb_strings(colors: np.ndarray) -> list[str]:
    colors_uint8 = np.clip(colors * 255, 0, 255).astype(np.uint8)
    return [f"rgb({r},{g},{b})" for r, g, b in colors_uint8]


def _extract_points_and_colors(
    point_cloud: o3d.geometry.PointCloud,
    max_points: int,
    fallback_color: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(point_cloud.points)
    sample_idx = _sample_indices(points.shape[0], max_points)
    sampled_points = points[sample_idx]

    if point_cloud.has_colors():
        colors = np.asarray(point_cloud.colors)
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
    max_points: int = DEFAULT_MAX_POINTS,
) -> go.Figure:
    sampled_points, sampled_colors = _extract_points_and_colors(
        point_cloud=point_cloud,
        max_points=max_points,
        fallback_color=(0.1, 0.5, 0.9),
    )

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=sampled_points[:, 0],
                y=sampled_points[:, 1],
                z=sampled_points[:, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "opacity": 0.9,
                    "color": _to_rgb_strings(sampled_colors),
                },
                name="Point Cloud",
            )
        ]
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene={
            "xaxis_title": "X",
            "yaxis_title": "Y",
            "zaxis_title": "Z",
            "aspectmode": "data",
        },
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
    max_points: int = DEFAULT_MAX_POINTS,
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

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=source_points[:, 0],
                y=source_points[:, 1],
                z=source_points[:, 2],
                mode="markers",
                marker={"size": 2, "opacity": 0.8, "color": "rgb(52,114,235)"},
                name="Source",
            ),
            go.Scatter3d(
                x=target_points[:, 0],
                y=target_points[:, 1],
                z=target_points[:, 2],
                mode="markers",
                marker={"size": 2, "opacity": 0.8, "color": "rgb(227,78,78)"},
                name="Target",
            ),
        ]
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        scene={
            "xaxis_title": "X",
            "yaxis_title": "Y",
            "zaxis_title": "Z",
            "aspectmode": "data",
        },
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
