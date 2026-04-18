"""Utility modules for point cloud processing."""

from .io_utils import (
    SUPPORTED_EXTENSIONS,
    clone_point_cloud,
    load_point_cloud_from_upload,
    point_cloud_to_bytes,
)
from .filter_ops import (
    apply_axis_aligned_crop,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
)
from .feature_ops import (
    CurvatureResult,
    NormalEstimationResult,
    run_normal_estimation,
    run_surface_curvature,
)
from .registration_ops import (
    CoarseRegistrationResult,
    RegistrationResult,
    run_global_registration,
    run_icp_registration,
)
from .segmentation_ops import (
    CurvatureRangeSegmentationResult,
    CurvatureSegmentationResult,
    EuclideanClusterResult,
    KMeansResult,
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_kmeans_clustering,
    segment_by_curvature,
    segment_by_curvature_range,
)
from .fitting_ops import (
    PlaneFitResult,
    SphereFitResult,
    run_plane_segmentation,
    run_sphere_segmentation,
)
from .viz_utils import (
    build_normal_figure,
    build_plane_fit_figure,
    build_point_cloud_figure,
    build_registration_figure,
    build_sphere_fit_figure,
)

__all__ = [
    "CoarseRegistrationResult",
    "CurvatureResult",
    "CurvatureRangeSegmentationResult",
    "CurvatureSegmentationResult",
    "EuclideanClusterResult",
    "KMeansResult",
    "NormalEstimationResult",
    "PlaneFitResult",
    "SUPPORTED_EXTENSIONS",
    "RegistrationResult",
    "SphereFitResult",
    "apply_axis_aligned_crop",
    "apply_pass_through_filter",
    "apply_random_downsample",
    "apply_radius_filter",
    "apply_statistical_filter",
    "apply_uniform_downsample",
    "apply_voxel_downsample",
    "build_normal_figure",
    "build_plane_fit_figure",
    "build_point_cloud_figure",
    "build_registration_figure",
    "build_sphere_fit_figure",
    "clone_point_cloud",
    "load_point_cloud_from_upload",
    "point_cloud_to_bytes",
    "run_dbscan_clustering",
    "run_euclidean_clustering",
    "run_fast_euclidean_clustering",
    "run_kmeans_clustering",
    "run_normal_estimation",
    "run_global_registration",
    "run_icp_registration",
    "run_plane_segmentation",
    "run_surface_curvature",
    "run_sphere_segmentation",
    "segment_by_curvature",
    "segment_by_curvature_range",
]
