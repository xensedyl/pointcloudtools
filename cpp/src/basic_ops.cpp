#include "pct/basic_ops.h"

#include <stdexcept>

namespace pct {

namespace {

void ensure_non_empty(const PointCloud& cloud) {
    if (cloud.IsEmpty()) {
        throw std::invalid_argument("Point cloud is empty.");
    }
}

}  // namespace

PointCloudBoundsResult run_point_cloud_bounds(const PointCloud& cloud) {
    ensure_non_empty(cloud);
    PointCloudBoundsResult result;
    result.min_bound = cloud.GetMinBound();
    result.max_bound = cloud.GetMaxBound();
    result.extent = result.max_bound - result.min_bound;
    result.point_count = static_cast<int>(cloud.points_.size());
    return result;
}

PointCloudStatisticsResult run_point_cloud_statistics(const PointCloud& cloud, int ddof) {
    ensure_non_empty(cloud);
    const auto n = static_cast<int>(cloud.points_.size());
    if (ddof < 0 || ddof >= n) {
        throw std::invalid_argument("ddof must satisfy 0 <= ddof < N.");
    }

    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : cloud.points_) mean += p;
    mean /= static_cast<double>(n);

    Eigen::Vector3d sq_sum = Eigen::Vector3d::Zero();
    for (const auto& p : cloud.points_) {
        const Eigen::Vector3d d = p - mean;
        sq_sum += d.cwiseProduct(d);
    }
    const double denom = static_cast<double>(n - ddof);
    const Eigen::Vector3d var = sq_sum / denom;
    const Eigen::Vector3d std_dev = var.cwiseSqrt();

    return PointCloudStatisticsResult{mean, var, std_dev, n, ddof};
}

PointCloudCovarianceResult run_point_cloud_covariance(const PointCloud& cloud) {
    ensure_non_empty(cloud);
    auto [center, covariance] = cloud.ComputeMeanAndCovariance();
    PointCloudCovarianceResult result;
    result.center = center;
    result.covariance = covariance;
    result.point_count = static_cast<int>(cloud.points_.size());
    return result;
}

PointCloudCentroidResult run_point_cloud_centroid(const PointCloud& cloud,
                                                  const std::string& method) {
    ensure_non_empty(cloud);
    PointCloudCentroidResult result;
    result.method = method;
    result.point_count = static_cast<int>(cloud.points_.size());

    if (method == "open3d") {
        result.center = cloud.GetCenter();
    } else if (method == "numpy_mean") {
        Eigen::Vector3d acc = Eigen::Vector3d::Zero();
        for (const auto& p : cloud.points_) acc += p;
        result.center = acc / static_cast<double>(cloud.points_.size());
    } else {
        throw std::invalid_argument("method must be 'open3d' or 'numpy_mean'.");
    }
    return result;
}

}  // namespace pct
