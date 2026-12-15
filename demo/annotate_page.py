"""Streamlit tab for blind dual human annotation of the Bluesky posts (145 rows incl. 15 supplemental).

Single-item annotation workspace for members A, B, C, and D:
- A: rows 1-145 (145 sentences) -> annotator_1
- B: rows 1-20  (20 sentences)  -> annotator_2
- C: rows 21-40 (20 sentences)  -> annotator_2
- D: rows 41-145 (105 sentences) -> annotator_2
"""

from __future__ import annotations

import copy
import html

import pandas as pd
import streamlit as st

import config
from demo.annotation_storage import (
    ANNOTATION_SHEET_REL,
    GitHubConfig,
    GitHubSyncError,
    MEMBER_ORDER,
    MEMBERS,
    build_member_dataframe,
    dataframe_to_csv_text,
    get_member_slice,
    load_base_sheet,
    load_member_annotations,
    normalize_label,
    normalize_note,
    resolve_github_config,
    save_member_annotations,
)

primaryColor = "#3182CE"

LABEL_DISPLAY = {
    "": "未標註",
    "positive": f"{config.EMOJI_POSITIVE} Positive（正向）",
    "negative": f"{config.EMOJI_NEGATIVE} Negative（負向）",
    "exclude": "Exclude（排除）",
}

LABEL_BADGE_TEXT = {
    "": "UNLABELED",
    "positive": f"{config.EMOJI_POSITIVE} POSITIVE",
    "negative": f"{config.EMOJI_NEGATIVE} NEGATIVE",
    "exclude": "EXCLUDE",
}

LABEL_COLORS = {
    "": "#4A5568",
    "positive": "#2F855A",
    "negative": "#C53030",
    "exclude": "#718096",
}


def _clear_member_widget_keys(member_id: str) -> None:
    prefix = f"focus_note_{member_id}_"
    for key in list(st.session_state.keys()):
        if key.startswith(prefix):
            del st.session_state[key]


def _normalize_records_map(
    records: dict[str, dict[str, str]],
    assigned_ids: list[str],
) -> dict[str, dict[str, str]]:
    clean: dict[str, dict[str, str]] = {}
    for ann_id in assigned_ids:
        rec = records.get(ann_id, {})
        clean[ann_id] = {
            "label": normalize_label(rec.get("label", "")),
            "note": normalize_note(rec.get("note", "")),
            "updated_at": str(rec.get("updated_at", "")).strip(),
        }
    return clean


def _ensure_member_loaded(
    member_id: str,
    base_sheet: pd.DataFrame,
    gh_cfg: GitHubConfig,
    force_reload: bool = False,
) -> None:
    draft_key = f"ann_draft_{member_id}"
    saved_key = f"ann_saved_{member_id}"
    source_key = f"ann_source_{member_id}"
    warn_key = f"ann_load_warn_{member_id}"

    assigned = get_member_slice(base_sheet, member_id)
    assigned_ids = assigned["annotation_id"].tolist()

    if not force_reload and draft_key in st.session_state:
        existing_draft = st.session_state.get(draft_key, {})
        if set(existing_draft.keys()) == set(assigned_ids):
            return

    warning_msg = None
    try:
        recs, src = load_member_annotations(member_id, base_sheet, gh_cfg=gh_cfg, prefer_remote=True)
    except GitHubSyncError as exc:
        warning_msg = f"讀取雲端進度失敗，已暫時改讀本機資料（{exc}）"
        recs, src = load_member_annotations(member_id, base_sheet, gh_cfg=None, prefer_remote=False)

    normalized = _normalize_records_map(recs, assigned_ids)
    st.session_state[draft_key] = copy.deepcopy(normalized)
    st.session_state[saved_key] = copy.deepcopy(normalized)
    st.session_state[source_key] = src
    st.session_state[warn_key] = warning_msg
    st.session_state.pop(f"ann_focus_idx_{member_id}", None)
    _clear_member_widget_keys(member_id)


def _count_unsaved_changes(member_id: str, assigned_ids: list[str]) -> int:
    draft = st.session_state.get(f"ann_draft_{member_id}", {})
    saved = st.session_state.get(f"ann_saved_{member_id}", {})
    changed = 0
    for ann_id in assigned_ids:
        d = draft.get(ann_id, {})
        s = saved.get(ann_id, {})
        if normalize_label(d.get("label", "")) != normalize_label(s.get("label", "")) or normalize_note(
            d.get("note", "")
        ) != normalize_note(s.get("note", "")):
            changed += 1
    return changed


def _sync_focus_note(member_id: str, ann_id: str) -> None:
    widget_val = st.session_state.get(f"focus_note_{member_id}_{ann_id}", "")
    draft = st.session_state[f"ann_draft_{member_id}"]
    draft[ann_id]["note"] = normalize_note(widget_val)


def _render_sentence_box(text: str) -> None:
    escaped = html.escape(text)
    st.markdown(
        f"<div style='background:#1A202C;border:1px solid #2D3748;border-left:4px solid #63B3ED;"
        f"border-radius:6px;padding:14px 16px;margin:8px 0 12px 0;"
        f"font-size:1.08rem;line-height:1.55;color:#F7FAFC;'>{escaped}</div>",
        unsafe_allow_html=True,
    )


def _render_label_badge(label: str) -> str:
    color = LABEL_COLORS.get(label, "#4A5568")
    text = LABEL_BADGE_TEXT.get(label, "UNLABELED")
    return (
        f"<div style='display:inline-block;padding:4px 10px;border-radius:6px;"
        f"background:{color};color:white;font-size:0.85rem;font-weight:600;'>{html.escape(text)}</div>"
    )


def _execute_save(
    member_id: str,
    base_sheet: pd.DataFrame,
    gh_cfg: GitHubConfig,
    is_final_submit: bool,
) -> bool:
    draft = st.session_state[f"ann_draft_{member_id}"]
    spinner_text = (
        "正在回傳至 GitHub 並更新標註表..."
        if gh_cfg.enabled
        else "正在儲存標註進度至本機..."
    )
    with st.spinner(spinner_text):
        try:
            result = save_member_annotations(
                member_id=member_id,
                draft=draft,
                base_sheet=base_sheet,
                gh_cfg=gh_cfg,
                is_final_submit=is_final_submit,
            )
        except GitHubSyncError as exc:
            st.error(
                f"雲端回傳至 GitHub 失敗：{exc}。"
                "您的標註仍保留於目前畫面中，建議先下載 CSV 備份。"
            )
            return False
        except Exception as exc:
            st.error(f"儲存失敗：{exc}")
            return False

    st.session_state[f"ann_saved_{member_id}"] = copy.deepcopy(draft)
    st.session_state[f"ann_source_{member_id}"] = "github" if result["synced_github"] else "local"
    st.session_state[f"ann_last_save_{member_id}"] = result
    return True


def render_annotation_page() -> None:
    """Render the Bluesky single-item annotation workspace inside a Streamlit tab."""
    st.subheader("Bluesky 資料標註")
    st.write(
        f"請依英文原句獨立判斷情緒極性：**{config.EMOJI_POSITIVE} 正向（positive）**、"
        f"**{config.EMOJI_NEGATIVE} 負向（negative）**，或 **排除（exclude：中性、諷刺、語意不清）**。"
    )

    try:
        base_sheet = load_base_sheet()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    gh_cfg = resolve_github_config(st.secrets)
    st.caption(
        f"目前標註表共 **{len(base_sheet)}** 則 Bluesky 貼文（含 15 則補標：`ann_131`–`ann_145`）。"
    )

    member_id = st.radio(
        "選擇組員",
        options=list(MEMBER_ORDER),
        horizontal=True,
        key="ann_active_member",
        label_visibility="collapsed",
    )
    spec = MEMBERS[member_id]
    _ensure_member_loaded(member_id, base_sheet, gh_cfg)

    load_warn = st.session_state.get(f"ann_load_warn_{member_id}")
    if load_warn:
        st.warning(load_warn)

    assigned = get_member_slice(base_sheet, member_id)
    assigned_ids = assigned["annotation_id"].tolist()
    draft = st.session_state[f"ann_draft_{member_id}"]

    counts = {"positive": 0, "negative": 0, "exclude": 0, "": 0}
    for aid in assigned_ids:
        counts[normalize_label(draft[aid].get("label", ""))] += 1
    n_total = len(assigned_ids)
    n_labeled = n_total - counts[""]
    n_unsaved = _count_unsaved_changes(member_id, assigned_ids)

    st.progress(min(max(n_labeled / n_total, 0.0), 1.0))

    st.markdown("---")

    # Single-item navigation state
    idx_key = f"ann_focus_idx_{member_id}"
    auto_key = f"ann_focus_auto_{member_id}"

    if idx_key not in st.session_state:
        first_unlabeled = 0
        for i, aid in enumerate(assigned_ids):
            if not normalize_label(draft[aid].get("label", "")):
                first_unlabeled = i
                break
        st.session_state[idx_key] = first_unlabeled

    cur_idx = min(max(int(st.session_state[idx_key]), 0), n_total - 1)
    st.session_state[idx_key] = cur_idx

    jump_key = f"focus_jump_{member_id}"
    st.session_state[jump_key] = cur_idx

    def _on_focus_jump() -> None:
        st.session_state[idx_key] = int(st.session_state[jump_key])

    nav_left, nav_mid, nav_right = st.columns([2.2, 1.1, 1.2])
    with nav_left:
        st.selectbox(
            "跳轉至指定句子",
            options=list(range(n_total)),
            format_func=lambda i: (
                f"第 {i + 1}/{n_total} 則 · {assigned.at[i, 'annotation_id']} · "
                f"{LABEL_DISPLAY[normalize_label(draft[assigned.at[i, 'annotation_id']].get('label', ''))]}"
            ),
            key=jump_key,
            on_change=_on_focus_jump,
        )

    row = assigned.iloc[cur_idx]
    ann_id = str(row["annotation_id"])
    cur_label = normalize_label(draft[ann_id].get("label", ""))
    cur_note = normalize_note(draft[ann_id].get("note", ""))

    with st.container(border=True):
        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(f"#### 第 {cur_idx + 1} / {n_total} 則 · `{ann_id}`")
        with top_r:
            st.markdown(
                f"<div style='text-align:right;'>{_render_label_badge(cur_label)}</div>",
                unsafe_allow_html=True,
            )

        _render_sentence_box(str(row["text"]))

        def _apply_focus_choice(new_label: str) -> None:
            draft[ann_id]["label"] = new_label
            if new_label and cur_idx < n_total - 1:
                st.session_state[idx_key] = cur_idx + 1

        b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.2, 0.8])
        with b1:
            if st.button(
                f"{config.EMOJI_POSITIVE} 正向 (positive)",
                type="primary" if cur_label == "positive" else "secondary",
                use_container_width=True,
                key=f"fbtn_pos_{member_id}_{ann_id}",
            ):
                _apply_focus_choice("positive")
                st.rerun()
        with b2:
            if st.button(
                f"{config.EMOJI_NEGATIVE} 負向 (negative)",
                type="primary" if cur_label == "negative" else "secondary",
                use_container_width=True,
                key=f"fbtn_neg_{member_id}_{ann_id}",
            ):
                _apply_focus_choice("negative")
                st.rerun()
        with b3:
            if st.button(
                "排除 (exclude)",
                type="primary" if cur_label == "exclude" else "secondary",
                use_container_width=True,
                key=f"fbtn_exc_{member_id}_{ann_id}",
            ):
                _apply_focus_choice("exclude")
                st.rerun()
        with b4:
            if st.button(
                "清除",
                use_container_width=True,
                key=f"fbtn_clr_{member_id}_{ann_id}",
            ):
                _apply_focus_choice("")
                st.rerun()

        fnote_key = f"focus_note_{member_id}_{ann_id}"
        if fnote_key not in st.session_state:
            st.session_state[fnote_key] = cur_note
        st.text_input(
            "備註（選填）",
            key=fnote_key,
            on_change=_sync_focus_note,
            args=(member_id, ann_id),
            placeholder="選填備註（例如：疑似反話、語意模糊等）",
        )

    p1, p2, p3 = st.columns([1, 2, 1])
    with p1:
        if st.button("上一則", disabled=cur_idx <= 0, use_container_width=True, key=f"fprev_{member_id}"):
            st.session_state[idx_key] = cur_idx - 1
            st.rerun()
    with p2:
        st.markdown(
            f"<div style='text-align:center;padding-top:6px;color:#A0AEC0;'>"
            f"第 <b>{cur_idx + 1}</b> / {n_total} 則</div>",
            unsafe_allow_html=True,
        )
    with p3:
        if st.button("下一則", disabled=cur_idx >= n_total - 1, use_container_width=True, key=f"fnext_{member_id}"):
            st.session_state[idx_key] = cur_idx + 1
            st.rerun()

    st.markdown("---")
    st.markdown("#### 儲存與回傳資料")

    missing_ids = [aid for aid in assigned_ids if not normalize_label(draft[aid].get("label", ""))]
    all_done = len(missing_ids) == 0

    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        save_label = (
            f"暫存進度並回傳（{n_labeled}/{n_total}）"
            if n_unsaved == 0
            else f"暫存進度並回傳（{n_unsaved} 筆變更）"
        )
        if st.button(
            save_label,
            key=f"btn_save_{member_id}",
            type="secondary" if all_done else "primary",
            use_container_width=True,
        ):
            if _execute_save(member_id, base_sheet, gh_cfg, is_final_submit=False):
                st.rerun()

    with c2:
        if st.button(
            f"確認完成並正式回傳（{n_labeled}/{n_total}）",
            key=f"btn_submit_{member_id}",
            type="primary" if all_done else "secondary",
            disabled=not all_done,
            use_container_width=True
        ):
            if _execute_save(member_id, base_sheet, gh_cfg, is_final_submit=True):
                st.rerun()

    with c3:
        export_df = build_member_dataframe(base_sheet, member_id, draft, include_text=True)
        csv_bytes = dataframe_to_csv_text(export_df).encode("utf-8-sig")
        st.download_button(
            label="下載 CSV 備份",
            data=csv_bytes,
            file_name=f"member_{member_id}_bluesky_annotations.csv",
            mime="text/csv",
            key=f"btn_dl_{member_id}",
            use_container_width=True,
        )

    last_save = st.session_state.get(f"ann_last_save_{member_id}")
    if last_save:
        if last_save["synced_github"]:
            link_part = (
                f" · [檢視 GitHub Commit]({last_save['commit_url']})"
                if last_save.get("commit_url")
                else ""
            )
            st.success(
                f"已回傳至 GitHub（`{spec.repo_rel_path}` 與 `{ANNOTATION_SHEET_REL}`），"
                f"共 {last_save['n_labeled']}/{last_save['n_total']} 則（UTC {last_save['saved_at']}）{link_part}"
            )
        else:
            st.success(
                f"已儲存至本機（`{spec.repo_rel_path}` 與 `{ANNOTATION_SHEET_REL}`），"
                f"共 {last_save['n_labeled']}/{last_save['n_total']} 則（UTC {last_save['saved_at']}）。"
            )
