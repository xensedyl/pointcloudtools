"""Export tab."""
from __future__ import annotations

import streamlit as st

from utils import point_cloud_to_bytes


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
