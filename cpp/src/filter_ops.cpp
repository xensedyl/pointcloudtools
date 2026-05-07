#include "pct/filter_ops.h"

#include <stdexcept>

namespace pct {

namespace {

void ensure_non_empty(const PointCloud& cloud) {
    if (cloud.IsEmpty()) {
        throw std::invalid_argument("Point cloud is empty.");
    }
}

int axis_index(const std::string& axis) {
    if (axis == "x") return 0;
    if (axis == "y") return 1;
    if (axis == "z") return 2;
    throw std::invalid_argument("Axis must be one of 'x', 'y', 'z'.");
}

}  // namespace

PointCloud apply_voxel_downsample(const PointCloud& cloud, double voxel_size) {
    ensure_non_empty(cloud);
    if (voxel_size <= 0.0) {
        throw std::invalid_argument("voxel_size must be positive.");
    }
    auto down = cloud.VoxelDownSample(voxel_size);
    return *down;
}

PointCloud apply_uniform_downsample(const PointCloud& cloud, int every_k_points) {
    ensure_non_empty(cloud);
    if (every_k_points < 1) {
        throw std::invalid_argument("every_k_points must be >= 1.");
    }
    auto down = cloud.UniformDownSample(static_cast<size_t>(every_k_points));
    return *down;
}

PointCloud apply_random_downsample(const PointCloud& cloud, double sampling_ratio) {
    ensure_non_empty(cloud);
    if (sampling_ratio <= 0.0 || sampling_ratio > 1.0) {
        throw std::invalid_argument("sampling_ratio must be in (0, 1].");
    }
    auto down = cloud.RandomDownSample(sampling_ratio);
    return *down;
}

PointCloud apply_statistical_filter(const PointCloud& cloud, int nb_neighbors, double std_ratio) {
    ensure_non_empty(cloud);
    auto [filtered, _indices] = cloud.RemoveStatisticalOutliers(
            static_cast<size_t>(nb_neighbors), std_ratio);
    return *filtered;
}

PointCloud apply_radius_filter(const PointCloud& cloud, int nb_points, double radius) {
    ensure_non_empty(cloud);
    auto [filtered, _indices] = cloud.RemoveRadiusOutliers(
            static_cast<size_t>(nb_points), radius);
    return *filtered;
}

PointCloud apply_pass_through_filter(const PointCloud& cloud,
                                     const std::string& axis,
                                     double min_value,
                                     double max_value) {
    ensure_non_empty(cloud);
    if (min_value > max_value) {
        throw std::invalid_argument("min_value must be <= max_value.");
    }
    const int idx = axis_index(axis);

    std::vector<size_t> indices;
    indices.reserve(cloud.points_.size());
    for (size_t i = 0; i < cloud.points_.size(); ++i) {
        const double v = cloud.points_[i][idx];
        if (v >= min_value && v <= max_value) {
            indices.push_back(i);
        }
    }
    if (indices.empty()) {
        throw std::invalid_argument("No points remain after pass-through filtering.");
    }
    auto selected = cloud.SelectByIndex(indices);
    return *selected;
}

PointCloud apply_axis_aligned_crop(const PointCloud& cloud,
                                   double x_min, double x_max,
                                   double y_min, double y_max,
                                   double z_min, double z_max) {
    ensure_non_empty(cloud);
    if (x_min > x_max || y_min > y_max || z_min > z_max) {
        throw std::invalid_argument("min must be <= max for each axis.");
    }

    std::vector<size_t> indices;
    indices.reserve(cloud.points_.size());
    for (size_t i = 0; i < cloud.points_.size(); ++i) {
        const auto& p = cloud.points_[i];
        if (p.x() >= x_min && p.x() <= x_max &&
            p.y() >= y_min && p.y() <= y_max &&
            p.z() >= z_min && p.z() <= z_max) {
            indices.push_back(i);
        }
    }
    if (indices.empty()) {
        throw std::invalid_argument("No points remain after axis-aligned cropping.");
    }
    auto selected = cloud.SelectByIndex(indices);
    return *selected;
}

}  // namespace pct
