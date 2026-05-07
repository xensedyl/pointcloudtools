#pragma once

#include "pct/common.h"

#include <tuple>

namespace pct {

struct DBSCANResult {
    PointCloud colored_cloud;
    std::vector<int> labels;
    int num_clusters;
};

DBSCANResult run_dbscan_clustering(const PointCloud& cloud, double eps, int min_points);

}  // namespace pct
