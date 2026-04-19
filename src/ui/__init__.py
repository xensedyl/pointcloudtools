"""UI modules for the Streamlit app."""

from .config import UI_FLOAT_FORMAT, UI_MAX_RENDER_POINTS
from .state import (
    apply_operation,
    clear_analysis_state,
    clear_registration_state,
    init_state,
    load_source,
    load_target,
    point_count,
    reset_processing_state,
)
from .views import render_before_after, render_overview, render_point_cloud_chart, render_sidebar
from .tabs import (
    render_cluster_tab,
    render_crop_tab,
    render_curvature_tab,
    render_downsample_tab,
    render_export_tab,
    render_feature_tab,
    render_fitting_tab,
    render_filter_tab,
    render_plane_fit_tab,
    render_registration_tab,
    render_sphere_fit_tab,
)

__all__ = [
    "UI_FLOAT_FORMAT",
    "UI_MAX_RENDER_POINTS",
    "apply_operation",
    "clear_analysis_state",
    "clear_registration_state",
    "init_state",
    "load_source",
    "load_target",
    "point_count",
    "render_before_after",
    "render_cluster_tab",
    "render_crop_tab",
    "render_curvature_tab",
    "render_downsample_tab",
    "render_export_tab",
    "render_feature_tab",
    "render_fitting_tab",
    "render_filter_tab",
    "render_overview",
    "render_plane_fit_tab",
    "render_point_cloud_chart",
    "render_registration_tab",
    "render_sidebar",
    "render_sphere_fit_tab",
    "reset_processing_state",
]
