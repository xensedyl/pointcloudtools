# PointCloudTools C++ Core (`pct_core`)

This directory holds the C++ reimplementation of the algorithms in `utils/`,
exposed back to Python via pybind11 as the `pct_core` extension module.

The Python layer (`utils/*.py`) automatically prefers `pct_core` when it is
importable and falls back to the original numpy implementation otherwise, so
the rest of the project (Streamlit UI, tests) keeps working whether or not
the extension is built.

## Layout

```
cpp/
├── CMakeLists.txt              # Build script (Open3D + pybind11)
├── include/pct/                # Public headers (one per module)
│   ├── common.h                # Result struct definitions
│   ├── basic_ops.h
│   ├── filter_ops.h
│   ├── segmentation_ops.h
│   ├── feature_ops.h           # (reserved, batch 2/3)
│   ├── registration_ops.h      # (reserved, batch 2/3)
│   └── fitting_ops.h           # (reserved, batch 2/3)
├── src/                        # Implementation files
│   ├── basic_ops.cpp
│   ├── filter_ops.cpp
│   ├── segmentation_ops.cpp
│   ├── feature_ops.cpp         # (placeholder)
│   ├── registration_ops.cpp    # (placeholder)
│   └── fitting_ops.cpp         # (placeholder)
└── bindings/
    └── pybind_module.cpp       # pybind11 entry point (PYBIND11_MODULE)
```

## Currently exposed (Batch 1, thin wrappers)

| C++ symbol | Wrapped Open3D API |
| --- | --- |
| `apply_voxel_downsample` | `PointCloud::VoxelDownSample` |
| `apply_uniform_downsample` | `PointCloud::UniformDownSample` |
| `apply_random_downsample` | `PointCloud::RandomDownSample` |
| `apply_statistical_filter` | `PointCloud::RemoveStatisticalOutliers` |
| `apply_radius_filter` | `PointCloud::RemoveRadiusOutliers` |
| `apply_pass_through_filter` | `PointCloud::SelectByIndex` (custom mask) |
| `apply_axis_aligned_crop` | `PointCloud::SelectByIndex` (custom mask) |
| `run_dbscan_clustering` | `PointCloud::ClusterDBSCAN` + colorise |
| `run_point_cloud_bounds` | `PointCloud::GetMinBound/GetMaxBound` |
| `run_point_cloud_statistics` | manual mean/var/std |
| `run_point_cloud_covariance` | `PointCloud::ComputeMeanAndCovariance` |
| `run_point_cloud_centroid` | `PointCloud::GetCenter` (or manual mean) |

Batches 2 and 3 (medium / heavy custom algorithms) are tracked in the
refactor plan and will be added to the source files reserved above.

## Build prerequisites (Windows)

1. **Visual Studio Build Tools 2022** (or full Visual Studio with the
   "Desktop development with C++" workload).
2. **CMake ≥ 3.20**: `winget install Kitware.CMake` or download from
   <https://cmake.org/download/>.
3. **Open3D C++ pre-built release** ≥ 0.19, matching MSVC + the C++17 ABI
   used by your toolchain. Download from
   <https://github.com/isl-org/Open3D/releases> (e.g. `open3d-devel-windows-amd64-0.19.0.zip`)
   and unzip somewhere stable, e.g. `C:\libs\Open3D-0.19.0`.
4. **pybind11** in your conda env: `pip install pybind11`.

## Build steps

From the repository root, in a Developer PowerShell / "x64 Native Tools
Command Prompt for VS 2022":

```powershell
conda activate plt
pip install pybind11

# Tell CMake where to find Open3D and pybind11:
$env:Open3D_DIR  = "C:\libs\Open3D-0.19.0\CMake"
$env:pybind11_DIR = (python -c "import pybind11, os; print(os.path.join(pybind11.get_cmake_dir()))")

cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64
cmake --build cpp/build --config Release
```

The compiled module (`pct_core.<tag>.pyd` on Windows, `pct_core.<tag>.so`
on Linux/macOS) lands in the repository root next to `utils/`, where it is
automatically picked up by `utils/_pct_backend.py`.

Verify the import:

```powershell
python -c "import pct_core; print('pct_core OK')"
python -c "from utils._pct_backend import HAS_CPP_BACKEND; print(HAS_CPP_BACKEND)"
```

`HAS_CPP_BACKEND` should now be `True`. Re-run the test suite to confirm
parity with the Python implementation:

```powershell
python -m pytest tests/test_pointcloud_ops.py -v
```

To force the Python fallback path (e.g. for benchmarking):

```powershell
$env:PCT_FORCE_PYTHON = "1"
python -m pytest tests/test_pointcloud_ops.py -v
```

## Linux / macOS

CMake invocation only differs in the generator:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
      -DOpen3D_DIR=/path/to/open3d/lib/cmake/Open3D \
      -Dpybind11_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build cpp/build -j
```

## Notes for future work

- **Batch 2** (numpy + Open3D mixed): mean/median/guided filter, normal
  estimation, surface curvature, curvature segmentation, convex hull,
  bounding boxes, elevation heatmap. These need Eigen rewrites of the
  numpy hot loops.
- **Batch 3** (heavy algorithmic): K-means, Euclidean / fast Euclidean
  clustering, region growing, RANSAC variants for sphere / line / circle,
  multi-plane / multi-line segmentation, PCA-based coarse registration,
  custom ICP variants. Some non-linear least squares routines (sphere /
  circle / quadric) currently use `scipy.optimize.least_squares` and need
  a C++ replacement (Ceres Solver is the recommended option).
- **ABI compatibility**: the Open3D pre-built release must use the same
  `_GLIBCXX_USE_CXX11_ABI` setting as your compiler on Linux. On Windows
  with MSVC this is not an issue.
