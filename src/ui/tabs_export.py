"""Export tab."""
from __future__ import annotations

from pathlib import Path
import re

import streamlit as st

from utils import point_cloud_to_bytes
from .workflow_export import build_workflow_script


_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_export_stem(value: str, fallback: str) -> str:
    stem = Path(str(value or "")).stem.strip()
    stem = _INVALID_FILENAME_CHARS.sub("_", stem)
    stem = re.sub(r"\s+", "_", stem).strip("._ ")
    return stem or fallback


def _sanitize_export_filename(value: str, fallback_stem: str, extension: str) -> str:
    suffix = f".{extension.lstrip('.')}"
    stem = _sanitize_export_stem(value, fallback=fallback_stem)
    return f"{stem}{suffix}"


def _get_cached_point_cloud_export(
    *,
    point_cloud,
    export_format: str,
    bytes_key: str,
    format_key: str,
    cloud_id_key: str,
):
    cloud_id = id(point_cloud)
    cached_bytes = st.session_state.get(bytes_key)
    cached_format = st.session_state.get(format_key)
    cached_cloud_id = st.session_state.get(cloud_id_key)
    if cached_bytes is not None and cached_format == export_format and cached_cloud_id == cloud_id:
        return cached_bytes

    export_bytes = point_cloud_to_bytes(point_cloud, export_format)
    st.session_state[bytes_key] = export_bytes
    st.session_state[format_key] = export_format
    st.session_state[cloud_id_key] = cloud_id
    return export_bytes


def render_export_tab() -> None:
    st.subheader("导出")

    source_current = st.session_state.source_current
    registered_source = st.session_state.registered_source

    export_format = st.selectbox("导出格式", options=["ply", "pcd", "xyz"], index=0)

    if source_current is not None:
        current_export_name = st.text_input(
            "当前点云导出名称",
            value="processed_source",
            help="不需要填写扩展名，系统会按所选导出格式自动补全。",
            key="current_point_cloud_export_name",
        )
        current_file_name = _sanitize_export_filename(
            current_export_name,
            fallback_stem="processed_source",
            extension=str(export_format),
        )
        try:
            current_bytes = _get_cached_point_cloud_export(
                point_cloud=source_current,
                export_format=str(export_format),
                bytes_key="current_export_bytes",
                format_key="current_export_format",
                cloud_id_key="current_export_cloud_id",
            )
        except ValueError as exc:
            st.session_state.current_export_bytes = None
            st.session_state.current_export_format = None
            st.session_state.current_export_cloud_id = None
            st.error(f"当前点云导出失败: {exc}")
        else:
            st.caption(f"下载文件名: `{current_file_name}`")
            st.download_button(
                label="下载当前处理点云",
                data=current_bytes,
                file_name=current_file_name,
                mime="application/octet-stream",
                use_container_width=True,
            )

    if registered_source is not None:
        registered_export_name = st.text_input(
            "配准结果导出名称",
            value="registered_source",
            help="不需要填写扩展名，系统会按所选导出格式自动补全。",
            key="registered_point_cloud_export_name",
        )
        registered_file_name = _sanitize_export_filename(
            registered_export_name,
            fallback_stem="registered_source",
            extension=str(export_format),
        )
        try:
            registered_bytes = _get_cached_point_cloud_export(
                point_cloud=registered_source,
                export_format=str(export_format),
                bytes_key="registered_export_bytes",
                format_key="registered_export_format",
                cloud_id_key="registered_export_cloud_id",
            )
        except ValueError as exc:
            st.session_state.registered_export_bytes = None
            st.session_state.registered_export_format = None
            st.session_state.registered_export_cloud_id = None
            st.error(f"配准结果导出失败: {exc}")
        else:
            st.caption(f"下载文件名: `{registered_file_name}`")
            st.download_button(
                label="下载配准后的 Source 点云",
                data=registered_bytes,
                file_name=registered_file_name,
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
    workflow_download_name = st.text_input(
        "流程脚本下载名称",
        value="pointcloud_workflow_export",
        help="不需要填写 .py，系统会自动补全。",
        key="workflow_script_download_name",
    )
    workflow_file_name = _sanitize_export_filename(
        workflow_download_name,
        fallback_stem="pointcloud_workflow_export",
        extension="py",
    )
    st.caption(f"下载文件名: `{workflow_file_name}`")
    st.download_button(
        label="下载处理流程脚本 (.py)",
        data=script_text.encode("utf-8"),
        file_name=workflow_file_name,
        mime="text/x-python",
        use_container_width=True,
    )

    st.markdown("##### 保存到项目 examples/ 目录")
    script_filename = st.text_input(
        "脚本文件名",
        value=workflow_file_name,
        help="将脚本直接保存到项目 examples/ 目录，便于本地直接运行。",
    )
    if st.button("保存脚本到 examples/", use_container_width=True):
        safe_name = _sanitize_export_filename(
            script_filename,
            fallback_stem="pointcloud_workflow_export",
            extension="py",
        )
        if not safe_name:
            st.error("文件名不能为空。")
        else:
            examples_dir = Path("examples")
            examples_dir.mkdir(parents=True, exist_ok=True)
            dst = examples_dir / safe_name
            dst.write_text(script_text, encoding="utf-8")
            st.success(f"已保存: {dst}")
