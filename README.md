# PointCloudTools

一个基于 `Open3D + Streamlit + Plotly` 的点云处理可视化项目，支持以下能力：

- 点云滤波：统计滤波、半径滤波、PassThrough 轴向裁剪
- 点云下采样：体素下采样、均匀下采样、随机下采样
- 点云聚类：DBSCAN 聚类（支持噪声点）
- 点云配准：ICP（点到点 / 点到面）
- 结果可视化与导出（PLY/PCD/XYZ）

## 目录结构

```text
pointcloudtools/
├── src/
│   └── app.py                 # Streamlit UI 主入口
├── utils/
│   ├── __init__.py
│   ├── io_utils.py            # 文件读写与序列化
│   ├── pointcloud_ops.py      # 点云算法
│   └── viz_utils.py           # Plotly 可视化辅助
├── pyproject.toml
└── README.md
```

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 启动 UI

```bash
streamlit run src/app.py
```
or
```bash
python -m streamlit run src/app.py
```

打开浏览器后可上传点云文件并进行滤波、下采样、聚类和配准。

## 开发检查

```bash
python -m compileall src utils tests
python -m pytest
```

## 支持格式

- 输入：`.ply`, `.pcd`, `.xyz`, `.xyzn`, `.xyzrgb`, `.pts`
- 导出：`PLY`, `PCD`, `XYZ`

## 工程规范说明

- 业务代码集中在 `src/`
- 算法和工具函数集中在 `utils/`
- 使用类型注解、模块分层和可读命名
- 预置 `ruff / mypy / pytest` 开发配置
# pointcloudtools
