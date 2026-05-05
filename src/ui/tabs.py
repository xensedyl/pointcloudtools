"""Tab renderers aggregator."""
from __future__ import annotations

from .tabs_basic import render_basic_tab
from .tabs_clustering import render_cluster_tab
from .tabs_export import render_export_tab
from .tabs_features import render_curvature_tab, render_feature_tab
from .tabs_filtering import render_crop_tab, render_downsample_tab, render_filter_tab
from .tabs_fitting import render_fitting_tab, render_plane_fit_tab, render_sphere_fit_tab
from .tabs_registration import render_registration_tab

__all__ = [
    "render_basic_tab",
    "render_cluster_tab",
    "render_crop_tab",
    "render_curvature_tab",
    "render_downsample_tab",
    "render_export_tab",
    "render_feature_tab",
    "render_fitting_tab",
    "render_filter_tab",
    "render_plane_fit_tab",
    "render_registration_tab",
    "render_sphere_fit_tab",
]
