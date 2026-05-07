#pragma once

#include <Eigen/Core>
#include <open3d/Open3D.h>
#include <vector>

namespace pct {

using PointCloud = open3d::geometry::PointCloud;

struct PointCloudBoundsResult {
    Eigen::Vector3d min_bound;
    Eigen::Vector3d max_bound;
    Eigen::Vector3d extent;
    int point_count;
};

struct PointCloudStatisticsResult {
    Eigen::Vector3d mean;
    Eigen::Vector3d variance;
    Eigen::Vector3d standard_deviation;
    int point_count;
    int ddof;
};

struct PointCloudCovarianceResult {
    Eigen::Vector3d center;
    Eigen::Matrix3d covariance;
    int point_count;
};

struct PointCloudCentroidResult {
    Eigen::Vector3d center;
    std::string method;
    int point_count;
};

}  // namespace pct
