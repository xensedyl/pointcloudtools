#pragma once

#include "pct/common.h"

namespace pct {

PointCloud apply_voxel_downsample(const PointCloud& cloud, double voxel_size);

PointCloud apply_uniform_downsample(const PointCloud& cloud, int every_k_points);

PointCloud apply_random_downsample(const PointCloud& cloud, double sampling_ratio);

PointCloud apply_statistical_filter(const PointCloud& cloud, int nb_neighbors, double std_ratio);

PointCloud apply_radius_filter(const PointCloud& cloud, int nb_points, double radius);

PointCloud apply_pass_through_filter(const PointCloud& cloud,
                                     const std::string& axis,
                                     double min_value,
                                     double max_value);

PointCloud apply_axis_aligned_crop(const PointCloud& cloud,
                                   double x_min, double x_max,
                                   double y_min, double y_max,
                                   double z_min, double z_max);

}  // namespace pct
