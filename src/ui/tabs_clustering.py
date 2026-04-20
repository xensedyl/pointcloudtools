"""Clustering tab."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    build_point_cloud_figure,
    clone_point_cloud,
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_kmeans_clustering,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    record_workflow_step,
)


def _store_cluster_result(
    *,
    clustered,
    labels: np.ndarray,
    num_clusters: int,
    method: str,
    params: dict[str, int | float],
    apply_op: str,
    apply_title: str,
    apply_selected_op: str,
    apply_selected_title: str,
) -> None:
    st.session_state.source_clustered = clustered
    st.session_state.source_cluster_labels = labels
    st.session_state.cluster_count = num_clusters
    st.session_state.cluster_last_method = method
    st.session_state.cluster_last_params = params
    st.session_state.cluster_last_apply_op = apply_op
    st.session_state.cluster_last_apply_title = apply_title
    st.session_state.cluster_last_apply_selected_op = apply_selected_op
    st.session_state.cluster_last_apply_selected_title = apply_selected_title


def _render_cluster_apply_area(
    *,
    source_current,
    method: str,
    empty_message: str,
    success_message: str,
    button_label: str,
    button_key: str,
) -> None:
    labels = st.session_state.source_cluster_labels
    if (
        st.session_state.source_clustered is None
        or labels is None
        or st.session_state.cluster_last_method != method
    ):
        return

    st.markdown("**更新当前点云**")
    st.caption("先查看聚类结果，再决定应用全部有效簇或只应用所选簇。")

    valid_labels = np.unique(np.asarray(labels, dtype=np.int32))
    valid_labels = valid_labels[valid_labels >= 0]
    cluster_options = [int(cluster_id) + 1 for cluster_id in valid_labels.tolist()]
    if cluster_options:
        selected_key = f"cluster_selected_labels_{method}"
        current_selected = st.session_state.get(selected_key)
        if not isinstance(current_selected, list):
            st.session_state[selected_key] = cluster_options[:1]

        select_all_col, clear_col = st.columns(2)
        with select_all_col:
            if st.button("全选簇", use_container_width=True, key=f"btn_cluster_select_all_{method}"):
                st.session_state[selected_key] = cluster_options
                st.rerun()
        with clear_col:
            if st.button("清空选择", use_container_width=True, key=f"btn_cluster_clear_selection_{method}"):
                st.session_state[selected_key] = []
                st.rerun()

        selected_clusters = st.multiselect(
            "选择要应用的簇",
            options=cluster_options,
            key=selected_key,
            help="簇编号从 1 开始，可多选。",
        )
        if selected_clusters:
            selected_cluster_labels = np.asarray(selected_clusters, dtype=np.int32) - 1
            selected_mask = np.isin(np.asarray(labels, dtype=np.int32), selected_cluster_labels)
            selected_indices = np.flatnonzero(selected_mask).astype(np.int32)
            if selected_indices.size > 0:
                st.caption(
                    "已选簇: "
                    + ", ".join([str(cluster_id) for cluster_id in selected_clusters])
                    + f" | 点数={int(selected_indices.size)}"
                )
                selected_cloud = source_current.select_by_index(selected_indices.tolist())
                st.plotly_chart(
                    build_point_cloud_figure(selected_cloud, "所选簇点云预览"),
                    use_container_width=True,
                )
            else:
                st.warning("当前所选簇没有有效点。")
        else:
            st.info("可在这里选择一个或多个簇，再应用到当前点云。")

    if st.button(button_label, use_container_width=True, key=button_key):
        selected_indices = np.flatnonzero(labels >= 0).astype(np.int32)
        if selected_indices.size == 0:
            st.warning(empty_message)
            return

        params = st.session_state.cluster_last_params or {}
        apply_op = st.session_state.cluster_last_apply_op
        apply_title = st.session_state.cluster_last_apply_title

        selected_cloud = source_current.select_by_index(selected_indices.tolist())
        st.session_state.source_current = clone_point_cloud(selected_cloud)
        clear_analysis_state()
        clear_registration_state()

        if apply_op:
            record_workflow_step(
                category="source",
                op=apply_op,
                title=apply_title,
                params=params,
            )

        st.success(success_message)
        st.rerun()

    selected_key = f"cluster_selected_labels_{method}"
    if st.button("应用所选簇到当前点云", use_container_width=True, key=f"{button_key}_selected"):
        selected_clusters = st.session_state.get(selected_key, [])
        if not isinstance(selected_clusters, list) or len(selected_clusters) == 0:
            st.warning("请先选择至少一个簇。")
            return

        selected_cluster_labels = np.asarray(selected_clusters, dtype=np.int32) - 1
        selected_mask = np.isin(np.asarray(labels, dtype=np.int32), selected_cluster_labels)
        selected_indices = np.flatnonzero(selected_mask).astype(np.int32)
        if selected_indices.size == 0:
            st.warning("所选簇没有有效点。")
            return

        params = dict(st.session_state.cluster_last_params or {})
        params["selected_clusters"] = [int(cluster_id) for cluster_id in selected_clusters]
        apply_op = st.session_state.cluster_last_apply_selected_op
        apply_title = st.session_state.cluster_last_apply_selected_title

        selected_cloud = source_current.select_by_index(selected_indices.tolist())
        st.session_state.source_current = clone_point_cloud(selected_cloud)
        clear_analysis_state()
        clear_registration_state()

        if apply_op:
            record_workflow_step(
                category="source",
                op=apply_op,
                title=apply_title,
                params=params,
            )

        st.success(f"已将所选簇应用到当前点云（簇: {selected_clusters}）。")
        st.rerun()


def _render_dbscan_module(source_current) -> None:
    st.caption(
        "密度聚类用法: 适合按密度自动分簇，能识别噪声点。"
        "先从较小的 eps 开始调参，簇碎可适当增大 eps；"
        "噪声过多可减小 min_points。"
    )
    eps = st.number_input(
        "邻域半径 eps（点与点的邻近距离阈值）",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.05,
        step=0.001,
        format=UI_FLOAT_FORMAT,
        key="cluster_dbscan_eps",
        help="半径越大，越容易把相邻区域合并为同一簇。",
    )
    min_points = st.number_input(
        "最小核心点邻域点数 min_points",
        min_value=1,
        max_value=1000000,
        value=20,
        key="cluster_dbscan_min_points",
        help="成为核心点所需的最少邻域点数，越大越严格。",
    )

    if st.button("运行 DBSCAN", use_container_width=True, key="btn_cluster_dbscan"):
        try:
            clustered, labels, num_clusters = run_dbscan_clustering(
                source_current,
                eps=float(eps),
                min_points=int(min_points),
            )
        except ValueError as exc:
            st.error(f"聚类失败: {exc}")
        else:
            _store_cluster_result(
                clustered=clustered,
                labels=labels,
                num_clusters=num_clusters,
                method="dbscan",
                params={
                    "eps": float(eps),
                    "min_points": int(min_points),
                },
                apply_op="run_dbscan_clustering_select_non_noise",
                apply_title="DBSCAN 聚类（保留有效簇）",
                apply_selected_op="run_dbscan_clustering_select_clusters",
                apply_selected_title="DBSCAN 聚类（更新为所选簇）",
            )
            noise_ratio = float(np.mean(labels < 0)) if labels.size else 0.0
            st.success(
                f"DBSCAN 完成: 识别 {num_clusters} 个簇, "
                f"噪声点比例 {noise_ratio * 100:.2f}%"
            )

    _render_cluster_apply_area(
        source_current=source_current,
        method="dbscan",
        empty_message="无有效簇点可应用（全部为噪声点）。",
        success_message="已将 DBSCAN 有效簇点应用到当前点云。",
        button_label="应用 DBSCAN 有效簇点到当前点云",
        button_key="btn_apply_cluster_dbscan",
    )


def _render_kmeans_module(source_current) -> None:
    st.caption(
        "K均值聚类用法: 适合已知大致簇数量的场景，速度快。"
        "k 过小会欠分割，k 过大可能过分割。"
    )
    k = st.number_input(
        "聚类数 k（目标簇数量）",
        min_value=1,
        max_value=1000000,
        value=3,
        key="cluster_kmeans_k",
        help="需要预先指定簇数量。",
    )
    max_iterations = st.number_input(
        "最大迭代次数",
        min_value=1,
        max_value=200000000,
        value=300,
        key="cluster_kmeans_max_iterations",
        help="达到该次数后停止迭代。",
    )
    tolerance = st.number_input(
        "收敛阈值 tolerance（质心位移阈值）",
        min_value=1e-12,
        max_value=1000.0,
        value=1e-5,
        step=1e-6,
        format=UI_FLOAT_FORMAT,
        key="cluster_kmeans_tolerance",
        help="质心最大位移小于该阈值时停止。",
    )
    random_seed = st.number_input(
        "随机种子",
        min_value=0,
        max_value=2147483647,
        value=42,
        key="cluster_kmeans_random_seed",
        help="用于初始化中心点，固定后结果可复现。",
    )

    if st.button("运行 KMeans", use_container_width=True, key="btn_cluster_kmeans"):
        try:
            result = run_kmeans_clustering(
                source_current,
                k=int(k),
                max_iterations=int(max_iterations),
                tolerance=float(tolerance),
                random_seed=int(random_seed),
            )
        except ValueError as exc:
            st.error(f"KMeans 聚类失败: {exc}")
        else:
            _store_cluster_result(
                clustered=result.colored_cloud,
                labels=result.labels,
                num_clusters=result.num_clusters,
                method="kmeans",
                params={
                    "k": int(k),
                    "max_iterations": int(max_iterations),
                    "tolerance": float(tolerance),
                    "random_seed": int(random_seed),
                },
                apply_op="run_kmeans_clustering_select_all",
                apply_title="KMeans 聚类（更新为聚类结果点集）",
                apply_selected_op="run_kmeans_clustering_select_clusters",
                apply_selected_title="KMeans 聚类（更新为所选簇）",
            )
            st.success(
                f"KMeans 完成: 簇数={result.num_clusters}, "
                f"迭代={result.n_iterations}, inertia={result.inertia:.6e}"
            )
            st.caption(
                "质心坐标（前 5 个）:\n"
                + np.array2string(
                    result.centroids[:5],
                    formatter={"float_kind": lambda x: f"{x: .6f}"},
                )
            )

    _render_cluster_apply_area(
        source_current=source_current,
        method="kmeans",
        empty_message="无聚类结果点可应用。",
        success_message="已将 KMeans 聚类结果应用到当前点云。",
        button_label="应用 KMeans 聚类结果到当前点云",
        button_key="btn_apply_cluster_kmeans",
    )


def _render_euclidean_module(source_current) -> None:
    st.caption(
        "欧式聚类（半径连通）用法: 通过半径邻域连通扩展形成簇。"
        "适合几何上互相分离的目标，通常比 DBSCAN 更直观。"
    )
    tolerance = st.number_input(
        "聚类半径 tolerance（近邻搜索半径）",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.05,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="cluster_euclidean_tolerance",
        help="两个点在该半径内则认为连通，半径越大簇越容易合并。",
    )
    min_cluster_size = st.number_input(
        "最小簇点数 min_cluster_size",
        min_value=1,
        max_value=200000000,
        value=20,
        key="cluster_euclidean_min_cluster_size",
        help="小于该点数的连通域将被视为噪声。",
    )
    max_cluster_size = st.number_input(
        "最大簇点数 max_cluster_size",
        min_value=1,
        max_value=1000000000,
        value=100000,
        key="cluster_euclidean_max_cluster_size",
        help="大于该点数的连通域会被忽略，可用于排除大背景。",
    )

    if st.button("运行欧式聚类", use_container_width=True, key="btn_cluster_euclidean"):
        try:
            result = run_euclidean_clustering(
                source_current,
                tolerance=float(tolerance),
                min_cluster_size=int(min_cluster_size),
                max_cluster_size=int(max_cluster_size),
            )
        except ValueError as exc:
            st.error(f"欧式聚类失败: {exc}")
        else:
            _store_cluster_result(
                clustered=result.colored_cloud,
                labels=result.labels,
                num_clusters=result.num_clusters,
                method="euclidean",
                params={
                    "tolerance": float(tolerance),
                    "min_cluster_size": int(min_cluster_size),
                    "max_cluster_size": int(max_cluster_size),
                },
                apply_op="run_euclidean_clustering_select_non_noise",
                apply_title="欧式聚类（保留有效簇）",
                apply_selected_op="run_euclidean_clustering_select_clusters",
                apply_selected_title="欧式聚类（更新为所选簇）",
            )

            noise_ratio = float(np.mean(result.labels < 0)) if result.labels.size else 0.0
            st.success(
                f"欧式聚类完成: 簇数={result.num_clusters}, "
                f"噪声点比例={noise_ratio * 100:.2f}%"
            )

            if result.cluster_sizes.size:
                sorted_sizes = np.sort(result.cluster_sizes)[::-1]
                st.caption(
                    f"簇大小统计: min={int(sorted_sizes.min())}, "
                    f"max={int(sorted_sizes.max())}, "
                    f"mean={float(sorted_sizes.mean()):.2f}"
                )
                st.caption(
                    "前 10 个簇大小（降序）: "
                    + np.array2string(sorted_sizes[:10], separator=", ")
                )
            else:
                st.warning("未找到满足大小约束的簇，请调整半径或簇大小阈值。")

    _render_cluster_apply_area(
        source_current=source_current,
        method="euclidean",
        empty_message="无有效簇点可应用。",
        success_message="已将欧式聚类有效簇点应用到当前点云。",
        button_label="应用欧式聚类有效簇点到当前点云",
        button_key="btn_apply_cluster_euclidean",
    )


def _render_fast_euclidean_module(source_current) -> None:
    st.caption(
        "快速欧式聚类（Hybrid近邻）用法: 与欧式聚类类似，"
        "但每次近邻搜索只取最多 max_n 个点。"
        "在大点云上通常更快，可通过 max_n 平衡速度与完整性。"
    )
    tolerance = st.number_input(
        "聚类半径 tolerance（近邻搜索半径）",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.05,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="fast_euclidean_tolerance",
        help="半径越大，簇更容易合并。",
    )
    max_n = st.number_input(
        "邻域最大点数 max_n（单次近邻搜索上限）",
        min_value=1,
        max_value=1000000,
        value=50,
        key="fast_euclidean_max_n",
        help="值越大越接近标准欧式聚类，值越小速度通常更快。",
    )
    min_cluster_size = st.number_input(
        "最小簇点数 min_cluster_size",
        min_value=1,
        max_value=200000000,
        value=20,
        key="fast_euclidean_min_cluster_size",
        help="小于该点数的连通域将被视为噪声。",
    )
    max_cluster_size = st.number_input(
        "最大簇点数 max_cluster_size",
        min_value=1,
        max_value=1000000000,
        value=100000,
        key="fast_euclidean_max_cluster_size",
        help="大于该点数的连通域会被忽略。",
    )

    if st.button("运行快速欧式聚类", use_container_width=True, key="btn_cluster_fast_euclidean"):
        try:
            result = run_fast_euclidean_clustering(
                source_current,
                tolerance=float(tolerance),
                max_n=int(max_n),
                min_cluster_size=int(min_cluster_size),
                max_cluster_size=int(max_cluster_size),
            )
        except ValueError as exc:
            st.error(f"快速欧式聚类失败: {exc}")
        else:
            _store_cluster_result(
                clustered=result.colored_cloud,
                labels=result.labels,
                num_clusters=result.num_clusters,
                method="fast_euclidean",
                params={
                    "tolerance": float(tolerance),
                    "max_n": int(max_n),
                    "min_cluster_size": int(min_cluster_size),
                    "max_cluster_size": int(max_cluster_size),
                },
                apply_op="run_fast_euclidean_clustering_select_non_noise",
                apply_title="快速欧式聚类（保留有效簇）",
                apply_selected_op="run_fast_euclidean_clustering_select_clusters",
                apply_selected_title="快速欧式聚类（更新为所选簇）",
            )

            noise_ratio = float(np.mean(result.labels < 0)) if result.labels.size else 0.0
            st.success(
                f"快速欧式聚类完成: 簇数={result.num_clusters}, "
                f"噪声点比例={noise_ratio * 100:.2f}%"
            )

            if result.cluster_sizes.size:
                sorted_sizes = np.sort(result.cluster_sizes)[::-1]
                st.caption(
                    f"簇大小统计: min={int(sorted_sizes.min())}, "
                    f"max={int(sorted_sizes.max())}, "
                    f"mean={float(sorted_sizes.mean()):.2f}"
                )
                st.caption(
                    "前 10 个簇大小（降序）: "
                    + np.array2string(sorted_sizes[:10], separator=", ")
                )
            else:
                st.warning("未找到满足大小约束的簇，请调整半径、max_n 或簇大小阈值。")

    _render_cluster_apply_area(
        source_current=source_current,
        method="fast_euclidean",
        empty_message="无有效簇点可应用。",
        success_message="已将快速欧式聚类有效簇点应用到当前点云。",
        button_label="应用快速欧式聚类有效簇点到当前点云",
        button_key="btn_apply_cluster_fast_euclidean",
    )


def render_cluster_tab() -> None:
    st.subheader("聚类")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.caption("选择不同的聚类模块分别配置和执行。")
    dbscan_tab, kmeans_tab, euclidean_tab, fast_euclidean_tab = st.tabs(
        ["DBSCAN", "KMeans", "欧式聚类", "快速欧式聚类"]
    )

    with dbscan_tab:
        _render_dbscan_module(source_current)

    with kmeans_tab:
        _render_kmeans_module(source_current)

    with euclidean_tab:
        _render_euclidean_module(source_current)

    with fast_euclidean_tab:
        _render_fast_euclidean_module(source_current)

    if st.session_state.source_clustered is not None:
        st.plotly_chart(
            build_point_cloud_figure(st.session_state.source_clustered, "聚类结果（颜色=簇ID）"),
            use_container_width=True,
        )
