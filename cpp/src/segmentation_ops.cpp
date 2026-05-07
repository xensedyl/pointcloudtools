#include "pct/segmentation_ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pct {

namespace {

void ensure_non_empty(const PointCloud& cloud) {
    if (cloud.IsEmpty()) {
        throw std::invalid_argument("Point cloud is empty.");
    }
}

// HSV -> RGB (h in [0,1], s/v in [0,1]).
Eigen::Vector3d hsv_to_rgb(double h, double s, double v) {
    const double c = v * s;
    const double hh = h * 6.0;
    const double x = c * (1.0 - std::fabs(std::fmod(hh, 2.0) - 1.0));
    double r = 0.0, g = 0.0, b = 0.0;
    if (hh < 1.0)      { r = c; g = x; }
    else if (hh < 2.0) { r = x; g = c; }
    else if (hh < 3.0) { g = c; b = x; }
    else if (hh < 4.0) { g = x; b = c; }
    else if (hh < 5.0) { r = x; b = c; }
    else               { r = c; b = x; }
    const double m = v - c;
    return {r + m, g + m, b + m};
}

PointCloud colorize_cluster_labels(const PointCloud& cloud,
                                   const std::vector<int>& labels,
                                   int num_clusters) {
    PointCloud colored(cloud);
    const size_t n = cloud.points_.size();
    std::vector<Eigen::Vector3d> colors(n, Eigen::Vector3d(0.5, 0.5, 0.5));

    std::vector<Eigen::Vector3d> palette;
    palette.reserve(std::max(num_clusters, 1));
    for (int i = 0; i < num_clusters; ++i) {
        const double h = static_cast<double>(i) / std::max(1, num_clusters);
        palette.push_back(hsv_to_rgb(h, 0.85, 0.95));
    }

    for (size_t i = 0; i < n; ++i) {
        const int lbl = labels[i];
        if (lbl >= 0 && lbl < num_clusters) {
            colors[i] = palette[lbl];
        }
    }
    colored.colors_ = std::move(colors);
    return colored;
}

}  // namespace

DBSCANResult run_dbscan_clustering(const PointCloud& cloud, double eps, int min_points) {
    ensure_non_empty(cloud);
    if (eps <= 0.0) {
        throw std::invalid_argument("eps must be > 0.");
    }
    if (min_points < 1) {
        throw std::invalid_argument("min_points must be >= 1.");
    }

    const auto labels_raw = cloud.ClusterDBSCAN(eps, static_cast<size_t>(min_points), false);
    std::vector<int> labels(labels_raw.begin(), labels_raw.end());

    int max_label = -1;
    for (int v : labels) max_label = std::max(max_label, v);
    const int num_clusters = max_label + 1;

    PointCloud colored = colorize_cluster_labels(cloud, labels, num_clusters);

    return DBSCANResult{std::move(colored), std::move(labels), num_clusters};
}

}  // namespace pct
