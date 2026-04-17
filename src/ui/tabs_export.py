"""Export tab."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils import point_cloud_to_bytes
from .workflow_export import build_workflow_script


def render_export_tab() -> None:
    st.subheader("导出")

    source_current = st.session_state.source_current
    registered_source = st.session_state.registered_source

    export_format = st.selectbox("导出格式", options=["ply", "pcd", "xyz"], index=0)

    if source_current is not None:
        try:
            current_bytes = point_cloud_to_bytes(source_current, export_format)
        except ValueError as exc:
            st.error(f"当前点云导出失败: {exc}")
        else:
            st.download_button(
                label="下载当前处理点云",
                data=current_bytes,
                file_name=f"processed_source.{export_format}",
                mime="application/octet-stream",
                use_container_width=True,
            )

    if registered_source is not None:
        try:
            registered_bytes = point_cloud_to_bytes(registered_source, export_format)
        except ValueError as exc:
            st.error(f"配准结果导出失败: {exc}")
        else:
            st.download_button(
                label="下载配准后的 Source 点云",
                data=registered_bytes,
                file_name=f"registered_source.{export_format}",
                mime="application/octet-stream",
                use_container_width=True,
            )

    st.divider()
    st.markdown("#### 导出处理流程脚本")
    workflow_steps = st.session_state.get("workflow_steps", [])
    if not isinstance(workflow_steps, list):
        workflow_steps = []

    if not workflow_steps:
        st.info("当前没有可导出的处理流程。请先执行会更新当前点云/配准结果的操作。")
        return

    script_text = build_workflow_script(workflow_steps)
    st.caption(f"已记录处理步骤: {len(workflow_steps)}")
    st.code(script_text, language="python")
    st.download_button(
        label="下载处理流程脚本 (.py)",
        data=script_text.encode("utf-8"),
        file_name="pointcloud_workflow_export.py",
        mime="text/x-python",
        use_container_width=True,
    )

    st.markdown("##### 保存到项目 examples/ 目录")
    script_filename = st.text_input(
        "脚本文件名",
        value="pointcloud_workflow_export.py",
        help="将脚本直接保存到项目 examples/ 目录，便于本地直接运行。",
    )
    if st.button("保存脚本到 examples/", use_container_width=True):
        safe_name = Path(script_filename).name.strip()
        if not safe_name:
            st.error("文件名不能为空。")
        elif not safe_name.endswith(".py"):
            st.error("脚本文件名必须以 .py 结尾。")
        else:
            examples_dir = Path("examples")
            examples_dir.mkdir(parents=True, exist_ok=True)
            dst = examples_dir / safe_name
            dst.write_text(script_text, encoding="utf-8")
            st.success(f"已保存: {dst}")
