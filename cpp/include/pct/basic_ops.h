#pragma once

#include "pct/common.h"

namespace pct {

PointCloudBoundsResult run_point_cloud_bounds(const PointCloud& cloud);

PointCloudStatisticsResult run_point_cloud_statistics(const PointCloud& cloud, int ddof = 1);

PointCloudCovarianceResult run_point_cloud_covariance(const PointCloud& cloud);

PointCloudCentroidResult run_point_cloud_centroid(const PointCloud& cloud,
                                                  const std::string& method = "open3d");

}  // namespace pct
