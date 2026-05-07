#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pct/basic_ops.h"
#include "pct/filter_ops.h"
#include "pct/segmentation_ops.h"

namespace py = pybind11;

PYBIND11_MODULE(pct_core, m) {
    m.doc() = "PointCloudTools C++ core (Open3D-backed) exposed via pybind11.";

    // Force-load Open3D's pybind module so PointCloud type conversions work.
    py::module_::import("open3d");

    // --- Result structs ----------------------------------------------------
    py::class_<pct::PointCloudBoundsResult>(m, "PointCloudBoundsResult")
        .def_readonly("min_bound", &pct::PointCloudBoundsResult::min_bound)
        .def_readonly("max_bound", &pct::PointCloudBoundsResult::max_bound)
        .def_readonly("extent", &pct::PointCloudBoundsResult::extent)
        .def_readonly("point_count", &pct::PointCloudBoundsResult::point_count);

    py::class_<pct::PointCloudStatisticsResult>(m, "PointCloudStatisticsResult")
        .def_readonly("mean", &pct::PointCloudStatisticsResult::mean)
        .def_readonly("variance", &pct::PointCloudStatisticsResult::variance)
        .def_readonly("standard_deviation", &pct::PointCloudStatisticsResult::standard_deviation)
        .def_readonly("point_count", &pct::PointCloudStatisticsResult::point_count)
        .def_readonly("ddof", &pct::PointCloudStatisticsResult::ddof);

    py::class_<pct::PointCloudCovarianceResult>(m, "PointCloudCovarianceResult")
        .def_readonly("center", &pct::PointCloudCovarianceResult::center)
        .def_readonly("covariance", &pct::PointCloudCovarianceResult::covariance)
        .def_readonly("point_count", &pct::PointCloudCovarianceResult::point_count);

    py::class_<pct::PointCloudCentroidResult>(m, "PointCloudCentroidResult")
        .def_readonly("center", &pct::PointCloudCentroidResult::center)
        .def_readonly("method", &pct::PointCloudCentroidResult::method)
        .def_readonly("point_count", &pct::PointCloudCentroidResult::point_count);

    py::class_<pct::DBSCANResult>(m, "DBSCANResult")
        .def_readonly("colored_cloud", &pct::DBSCANResult::colored_cloud)
        .def_readonly("labels", &pct::DBSCANResult::labels)
        .def_readonly("num_clusters", &pct::DBSCANResult::num_clusters);

    // --- filter_ops --------------------------------------------------------
    m.def("apply_voxel_downsample", &pct::apply_voxel_downsample,
          py::arg("cloud"), py::arg("voxel_size"));
    m.def("apply_uniform_downsample", &pct::apply_uniform_downsample,
          py::arg("cloud"), py::arg("every_k_points"));
    m.def("apply_random_downsample", &pct::apply_random_downsample,
          py::arg("cloud"), py::arg("sampling_ratio"));
    m.def("apply_statistical_filter", &pct::apply_statistical_filter,
          py::arg("cloud"), py::arg("nb_neighbors"), py::arg("std_ratio"));
    m.def("apply_radius_filter", &pct::apply_radius_filter,
          py::arg("cloud"), py::arg("nb_points"), py::arg("radius"));
    m.def("apply_pass_through_filter", &pct::apply_pass_through_filter,
          py::arg("cloud"), py::arg("axis"), py::arg("min_value"), py::arg("max_value"));
    m.def("apply_axis_aligned_crop", &pct::apply_axis_aligned_crop,
          py::arg("cloud"),
          py::arg("x_min"), py::arg("x_max"),
          py::arg("y_min"), py::arg("y_max"),
          py::arg("z_min"), py::arg("z_max"));

    // --- basic_ops ---------------------------------------------------------
    m.def("run_point_cloud_bounds", &pct::run_point_cloud_bounds, py::arg("cloud"));
    m.def("run_point_cloud_statistics", &pct::run_point_cloud_statistics,
          py::arg("cloud"), py::arg("ddof") = 1);
    m.def("run_point_cloud_covariance", &pct::run_point_cloud_covariance, py::arg("cloud"));
    m.def("run_point_cloud_centroid", &pct::run_point_cloud_centroid,
          py::arg("cloud"), py::arg("method") = std::string("open3d"));

    // --- segmentation_ops --------------------------------------------------
    m.def("run_dbscan_clustering", &pct::run_dbscan_clustering,
          py::arg("cloud"), py::arg("eps"), py::arg("min_points"));
}
