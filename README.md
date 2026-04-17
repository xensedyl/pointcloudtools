# PointCloudTools

一个基于 `Open3D + Streamlit + Plotly` 的点云处理可视化项目，支持以下能力：

- 点云滤波：统计滤波、半径滤波、PassThrough 轴向裁剪
- 点云下采样：体素下采样、均匀下采样、随机下采样
- 点云聚类：DBSCAN 聚类（支持噪声点）
- 点云配准：ICP（点到点 / 点到面）
- 结果可视化与导出（PLY/PCD/XYZ）

## 目录结构

```text
pointcloudtools_web/
├── src/
│   ├── __init__.py
│   └── app.py                 # Streamlit UI 主入口
├── utils/
│   ├── __init__.py
│   ├── io_utils.py            # 文件读写与序列化
│   ├── filter_ops.py          # 滤波算法
│   ├── segmentation_ops.py    # 聚类/分割算法
│   ├── registration_ops.py    # 配准算法
│   ├── feature_ops.py         # 特征计算
│   ├── fitting_ops.py         # 拟合算法
│   └── viz_utils.py           # Plotly 可视化辅助
├── tests/
│   └── test_pointcloud_ops.py
├── pyproject.toml
└── README.md
```

## 环境准备

```bash
# 1. 创建 conda 虚拟环境（Python 3.10）
conda create -n pointcloudtools python=3.10 -y

# 2. 激活环境
conda activate pointcloudtools

# 3. 以可编辑模式安装项目 + 开发依赖（pytest / ruff / mypy）
pip install -e ".[dev]"

# 如果只需要运行，不做开发，可以省略 [dev]：
# pip install -e .
```

> **依赖说明**：`pip install -e ".[dev]"` 会一次性安装以下内容：
>
> | 类别 | 包 |
> |------|----|
> | 运行依赖 | `numpy`, `open3d`, `plotly`, `streamlit` |
> | 开发依赖 | `pytest`, `ruff`, `mypy` |
>
> `-e`（editable）表示以开发模式安装，源码修改后无需重新安装即可生效。

## 启动 UI

```bash
python -m streamlit run src/app.py
```

打开浏览器后可上传点云文件并进行滤波、下采样、聚类和配准等操作。

## 浏览器兼容性说明

- 建议使用较新版本浏览器运行 Web 可视化。
- 已验证 `Firefox 149.0.2` 可正常显示点云与坐标轴。
- 低版本浏览器（例如 `Firefox 130.x`）可能出现“点数已加载但画布空白”的渲染兼容问题，本项目不再针对该版本做兼容支持。

## 开发检查

```bash
python -m compileall src utils tests
python -m pytest
```

## 支持格式

- 输入：`.ply`, `.pcd`, `.xyz`, `.xyzn`, `.xyzrgb`, `.pts`,  `.txt`
- 导出：`PLY`, `PCD`, `XYZ`

## 工程规范说明

- 业务代码集中在 `src/`
- 算法和工具函数集中在 `utils/`
- 使用类型注解、模块分层和可读命名
- 预置 `ruff / mypy / pytest` 开发配置
