"""Bluesky dual-annotation storage, member slicing, merging, and GitHub sync.

Member assignment across the 145-row blind Bluesky sheet (`data/annotation_sheet.csv`):
- Member A: rows 1–145 (145 sentences, incl. 15 supplemental) -> `annotator_1`
- Member B: rows 1–20  (20 sentences)  -> `annotator_2`
- Member C: rows 21–40 (20 sentences)  -> `annotator_2`
- Member D: rows 41–145 (105 sentences, incl. 15 supplemental) -> `annotator_2`

Each member writes to their own isolated CSV (`data/annotations/member_<X>.csv`) so
concurrent submissions never overwrite each other and blind annotation is preserved.
On every save/submit, the four member files are also merged into `data/annotation_sheet.csv`
in the exact schema required by `src/build_selected_texts.py` and `run_all.py`.

Persistence modes:
1. GitHub API sync (recommended for Streamlit Community Cloud): enabled automatically
   when a GitHub token is provided via `st.secrets` or `GITHUB_TOKEN` env var. Commits
   both the member CSV and merged `data/annotation_sheet.csv` to the configured branch
   (with automatic SHA conflict retry), and mirrors locally.
2. Local filesystem mode: used automatically when running locally without a GitHub token.
"""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GITHUB_REPO = "HL72/NLP_EmojiAnalysis"
DEFAULT_GITHUB_BRANCH = "main"

ANNOTATION_SHEET_REL = "data/annotation_sheet.csv"
ANNOTATIONS_DIR_REL = "data/annotations"

ANNOTATION_SHEET_PATH = ROOT_DIR / ANNOTATION_SHEET_REL
ANNOTATIONS_DIR = ROOT_DIR / ANNOTATIONS_DIR_REL

VALID_LABELS = ("positive", "negative", "exclude")
VALID_LABEL_SET = frozenset(VALID_LABELS)

SHEET_COLUMNS = [
    "annotation_id",
    "candidate_id",
    "source_platform",
    "year_month",
    "text",
    "annotator_1",
    "annotator_2",
    "notes",
]

MEMBER_COLUMNS = [
    "annotation_id",
    "candidate_id",
    "member",
    "slot",
    "label",
    "note",
    "updated_at",
]


@dataclass(frozen=True)
class MemberAssignment:
    member_id: str
    display_name: str
    slot: str  # "annotator_1" or "annotator_2"
    start_idx: int  # 0-based inclusive
    end_idx: int  # 0-based exclusive
    summary: str

    @property
    def count(self) -> int:
        return self.end_idx - self.start_idx

    @property
    def human_range(self) -> str:
        return f"第 {self.start_idx + 1}–{self.end_idx} 則（共 {self.count} 則）"

    @property
    def repo_rel_path(self) -> str:
        return f"{ANNOTATIONS_DIR_REL}/member_{self.member_id}.csv"

    @property
    def local_path(self) -> Path:
        return ANNOTATIONS_DIR / f"member_{self.member_id}.csv"


MEMBERS: dict[str, MemberAssignment] = {
    "A": MemberAssignment(
        member_id="A",
        display_name="組員 A",
        slot="annotator_1",
        start_idx=0,
        end_idx=145,
        summary="整份 Bluesky（第 1–145 則，共 145 則；含 15 則補標）",
    ),
    "B": MemberAssignment(
        member_id="B",
        display_name="組員 B",
        slot="annotator_2",
        start_idx=0,
        end_idx=20,
        summary="分工段落 1（第 1–20 則，共 20 則）",
    ),
    "C": MemberAssignment(
        member_id="C",
        display_name="組員 C",
        slot="annotator_2",
        start_idx=20,
        end_idx=40,
        summary="分工段落 2（第 21–40 則，共 20 則）",
    ),
    "D": MemberAssignment(
        member_id="D",
        display_name="組員 D",
        slot="annotator_2",
        start_idx=40,
        end_idx=145,
        summary="分工段落 3（第 41–145 則，共 105 則；含 15 則補標）",
    ),
}

MEMBER_ORDER = ("A", "B", "C", "D")


@dataclass(frozen=True)
class GitHubConfig:
    token: str
    repo: str
    branch: str

    @property
    def enabled(self) -> bool:
        t = self.token.strip()
        if not t:
            return False
        placeholder_prefixes = ("YOUR_", "ghp_xxxx", "github_pat_xxxx", "<")
        return not any(t.startswith(p) for p in placeholder_prefixes)


class GitHubSyncError(RuntimeError):
    """Raised when reading from or writing to the GitHub Contents API fails."""


def resolve_github_config(secrets_obj: Any = None) -> GitHubConfig:
    """Read GitHub sync settings from Streamlit secrets (if provided) or environment vars."""
    token = ""
    repo = ""
    branch = ""

    if secrets_obj is not None:
        try:
            gh_section = secrets_obj.get("github", None) if hasattr(secrets_obj, "get") else None
            if gh_section is None and "github" in secrets_obj:
                gh_section = secrets_obj["github"]
            if gh_section:
                token = str(gh_section.get("token", "") or "").strip()
                repo = str(gh_section.get("repo", "") or "").strip()
                branch = str(gh_section.get("branch", "") or "").strip()
        except Exception:
            pass

        if not token:
            for key in ("GITHUB_TOKEN", "github_token"):
                try:
                    val = secrets_obj[key]
                    if val:
                        token = str(val).strip()
                        break
                except Exception:
                    continue
        if not repo:
            for key in ("GITHUB_REPO", "github_repo"):
                try:
                    val = secrets_obj[key]
                    if val:
                        repo = str(val).strip()
                        break
                except Exception:
                    continue
        if not branch:
            for key in ("GITHUB_BRANCH", "github_branch"):
                try:
                    val = secrets_obj[key]
                    if val:
                        branch = str(val).strip()
                        break
                except Exception:
                    continue

    token = token or os.environ.get("GITHUB_TOKEN", "").strip()
    repo = repo or os.environ.get("GITHUB_REPO", "").strip() or DEFAULT_GITHUB_REPO
    branch = branch or os.environ.get("GITHUB_BRANCH", "").strip() or DEFAULT_GITHUB_BRANCH
    return GitHubConfig(token=token, repo=repo, branch=branch)


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def github_get_file(cfg: GitHubConfig, repo_rel_path: str, timeout: int = 15) -> tuple[str | None, str | None]:
    """Fetch a UTF-8 text file and its blob SHA from GitHub Contents API.

    Returns (None, None) if the file does not exist yet (404).
    """
    if not cfg.enabled:
        return None, None

    url = f"https://api.github.com/repos/{cfg.repo}/contents/{repo_rel_path}"
    try:
        resp = requests.get(
            url,
            headers=_github_headers(cfg.token),
            params={"ref": cfg.branch},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise GitHubSyncError(f"無法連線至 GitHub API：{exc}") from exc

    if resp.status_code == 404:
        return None, None
    if resp.status_code in (401, 403):
        raise GitHubSyncError(
            f"GitHub 權限驗證失敗（HTTP {resp.status_code}）。請檢查 Token 是否有效且具備 "
            f"`Contents: Read and write` 權限。"
        )
    if resp.status_code != 200:
        raise GitHubSyncError(f"讀取 GitHub 檔案 `{repo_rel_path}` 失敗（HTTP {resp.status_code}）：{resp.text[:200]}")

    payload = resp.json()
    raw_b64 = payload.get("content", "")
    sha = payload.get("sha")
    content_bytes = base64.b64decode(raw_b64)
    return content_bytes.decode("utf-8-sig"), sha


def github_put_file(
    cfg: GitHubConfig,
    repo_rel_path: str,
    content_text: str,
    commit_message: str,
    sha: str | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Create or update a UTF-8-SIG file in GitHub via the Contents API."""
    if not cfg.enabled:
        raise GitHubSyncError("GitHub 同步尚未設定。")

    url = f"https://api.github.com/repos/{cfg.repo}/contents/{repo_rel_path}"
    encoded = base64.b64encode(content_text.encode("utf-8-sig")).decode("ascii")
    body: dict[str, Any] = {
        "message": commit_message,
        "content": encoded,
        "branch": cfg.branch,
    }
    if sha:
        body["sha"] = sha

    try:
        resp = requests.put(
            url,
            headers=_github_headers(cfg.token),
            json=body,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise GitHubSyncError(f"寫入 GitHub API 時網路失敗：{exc}") from exc

    if resp.status_code in (200, 201):
        return resp.json()
    if resp.status_code in (401, 403):
        raise GitHubSyncError(
            f"GitHub 寫入遭拒（HTTP {resp.status_code}）。請確認 Token 具備目標儲存庫 "
            f"`{cfg.repo}` 的 `Contents: Read and write` 權限。"
        )
    if resp.status_code in (409, 422):
        raise GitHubSyncError(f"CONFLICT:{resp.status_code}:{resp.text[:200]}")
    raise GitHubSyncError(f"寫入 GitHub 檔案 `{repo_rel_path}` 失敗（HTTP {resp.status_code}）：{resp.text[:200]}")


def normalize_label(value: Any) -> str:
    """Normalize an annotation label to 'positive' | 'negative' | 'exclude' | ''."""
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned in VALID_LABEL_SET else ""


def normalize_note(value: Any) -> str:
    """Normalize optional free-text note."""
    return str(value or "").strip()


def load_base_sheet(local_path: Path = ANNOTATION_SHEET_PATH) -> pd.DataFrame:
    """Load the blind Bluesky annotation sheet from disk."""
    if not local_path.exists():
        raise FileNotFoundError(
            f"找不到 Bluesky 標註表 `{local_path}`。請先執行 `python src/build_selected_texts.py`。"
        )
    df = pd.read_csv(local_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for col in SHEET_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[SHEET_COLUMNS].copy()
    df["annotator_1"] = df["annotator_1"].map(normalize_label)
    df["annotator_2"] = df["annotator_2"].map(normalize_label)
    return df


def get_member_slice(base_sheet: pd.DataFrame, member_id: str) -> pd.DataFrame:
    """Return the ordered subset of rows assigned to a given member."""
    spec = MEMBERS[member_id]
    return base_sheet.iloc[spec.start_idx : spec.end_idx].copy().reset_index(drop=True)


def parse_member_csv_text(csv_text: str, member_id: str, base_sheet: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Parse a member CSV (from disk, GitHub, or manual upload) into {annotation_id: {label, note, updated_at}}."""
    df = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    assigned = get_member_slice(base_sheet, member_id)
    valid_ann_ids = set(assigned["annotation_id"])
    cand_to_ann = dict(zip(assigned["candidate_id"], assigned["annotation_id"]))

    records: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        ann_id = str(row.get("annotation_id", "")).strip()
        if ann_id not in valid_ann_ids:
            cand_id = str(row.get("candidate_id", "")).strip()
            ann_id = cand_to_ann.get(cand_id, "")
        if ann_id not in valid_ann_ids:
            continue

        # Support standard member CSV ('label', 'note') or raw annotation_sheet columns
        spec = MEMBERS[member_id]
        raw_label = row.get("label", "") if "label" in df.columns else row.get(spec.slot, "")
        raw_note = row.get("note", "") if "note" in df.columns else row.get("notes", "")
        records[ann_id] = {
            "label": normalize_label(raw_label),
            "note": normalize_note(raw_note),
            "updated_at": str(row.get("updated_at", "")).strip(),
        }
    return records


def build_member_dataframe(
    base_sheet: pd.DataFrame,
    member_id: str,
    draft: dict[str, dict[str, str]],
    include_text: bool = False,
    timestamp: str | None = None,
) -> pd.DataFrame:
    """Build a canonical CSV DataFrame for a member's assigned rows."""
    spec = MEMBERS[member_id]
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assigned = get_member_slice(base_sheet, member_id)

    rows: list[dict[str, str]] = []
    for _, row in assigned.iterrows():
        ann_id = row["annotation_id"]
        entry = draft.get(ann_id, {})
        label = normalize_label(entry.get("label", ""))
        note = normalize_note(entry.get("note", ""))
        item_ts = str(entry.get("updated_at", "")).strip()
        if label or note:
            item_ts = ts if timestamp is not None or not item_ts else item_ts
        rec: dict[str, str] = {
            "annotation_id": ann_id,
            "candidate_id": row["candidate_id"],
            "member": member_id,
            "slot": spec.slot,
        }
        if include_text:
            rec["text"] = row["text"]
        rec["label"] = label
        rec["note"] = note
        rec["updated_at"] = item_ts
        rows.append(rec)

    cols = (
        ["annotation_id", "candidate_id", "member", "slot", "text", "label", "note", "updated_at"]
        if include_text
        else MEMBER_COLUMNS
    )
    return pd.DataFrame(rows, columns=cols)


def dataframe_to_csv_text(df: pd.DataFrame) -> str:
    """Serialize DataFrame to clean LF CSV string."""
    return df.to_csv(index=False, lineterminator="\n")


def load_member_annotations(
    member_id: str,
    base_sheet: pd.DataFrame,
    gh_cfg: GitHubConfig | None = None,
    prefer_remote: bool = True,
) -> tuple[dict[str, dict[str, str]], str]:
    """Load saved annotations for a member.

    Returns (records_dict, source_label), where source_label is one of:
    'github', 'local', 'sheet_fallback', or 'empty'.
    """
    spec = MEMBERS[member_id]

    if prefer_remote and gh_cfg and gh_cfg.enabled:
        remote_text, _ = github_get_file(gh_cfg, spec.repo_rel_path)
        if remote_text is not None:
            return parse_member_csv_text(remote_text, member_id, base_sheet), "github"

    if spec.local_path.exists():
        local_text = spec.local_path.read_text(encoding="utf-8-sig")
        return parse_member_csv_text(local_text, member_id, base_sheet), "local"

    # Fallback: preserve any pre-existing labels already present in annotation_sheet.csv
    assigned = get_member_slice(base_sheet, member_id)
    fallback_records: dict[str, dict[str, str]] = {}
    has_any = False
    for _, row in assigned.iterrows():
        lbl = normalize_label(row[spec.slot])
        if lbl:
            has_any = True
            fallback_records[row["annotation_id"]] = {"label": lbl, "note": "", "updated_at": ""}
    if has_any:
        return fallback_records, "sheet_fallback"
    return {}, "empty"


def load_all_member_annotations(
    base_sheet: pd.DataFrame,
    gh_cfg: GitHubConfig | None = None,
    prefer_remote: bool = True,
) -> tuple[dict[str, dict[str, dict[str, str]]], dict[str, str], str | None]:
    """Load all four members' annotations. Returns (all_records, sources, warning_msg)."""
    all_records: dict[str, dict[str, dict[str, str]]] = {}
    sources: dict[str, str] = {}
    warning_msg: str | None = None

    use_remote = bool(prefer_remote and gh_cfg and gh_cfg.enabled)
    for mid in MEMBER_ORDER:
        try:
            recs, src = load_member_annotations(mid, base_sheet, gh_cfg=gh_cfg, prefer_remote=use_remote)
            all_records[mid] = recs
            sources[mid] = src
        except GitHubSyncError as exc:
            warning_msg = f"雲端讀取失敗，已改用本機快取（{exc}）"
            use_remote = False
            recs, src = load_member_annotations(mid, base_sheet, gh_cfg=None, prefer_remote=False)
            all_records[mid] = recs
            sources[mid] = src
    return all_records, sources, warning_msg


def merge_annotations_into_sheet(
    base_sheet: pd.DataFrame,
    all_member_records: dict[str, dict[str, dict[str, str]]],
) -> pd.DataFrame:
    """Merge A (annotator_1) and B/C/D (annotator_2) into canonical annotation_sheet.csv."""
    merged = base_sheet[SHEET_COLUMNS].copy().reset_index(drop=True)

    # Start with existing values only for members that do not yet have any saved records
    ann1_col = list(merged["annotator_1"].map(normalize_label))
    ann2_col = list(merged["annotator_2"].map(normalize_label))
    notes_by_row: list[list[str]] = [[] for _ in range(len(merged))]

    for mid in MEMBER_ORDER:
        spec = MEMBERS[mid]
        member_recs = all_member_records.get(mid)
        if not member_recs:
            continue
        for idx in range(spec.start_idx, min(spec.end_idx, len(merged))):
            ann_id = merged.at[idx, "annotation_id"]
            rec = member_recs.get(ann_id)
            if rec is None:
                continue
            lbl = normalize_label(rec.get("label", ""))
            note = normalize_note(rec.get("note", ""))
            if spec.slot == "annotator_1":
                ann1_col[idx] = lbl
            else:
                ann2_col[idx] = lbl
            if note:
                notes_by_row[idx].append(f"[{mid}] {note}")

    merged["annotator_1"] = ann1_col
    merged["annotator_2"] = ann2_col
    merged["notes"] = [" | ".join(parts) for parts in notes_by_row]
    return merged


def _github_put_with_retry(
    cfg: GitHubConfig,
    repo_rel_path: str,
    build_content_fn,
    commit_message: str,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Commit a file via GitHub Contents API with automatic SHA refresh on 409/422 conflicts."""
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        _, sha = github_get_file(cfg, repo_rel_path)
        content_text = build_content_fn()
        try:
            return github_put_file(cfg, repo_rel_path, content_text, commit_message, sha=sha)
        except GitHubSyncError as exc:
            if str(exc).startswith("CONFLICT:") and attempt < max_attempts - 1:
                last_err = exc
                continue
            raise
    raise GitHubSyncError(f"多次重試後仍發生 GitHub 版本衝突：{last_err}")


def save_member_annotations(
    member_id: str,
    draft: dict[str, dict[str, str]],
    base_sheet: pd.DataFrame,
    gh_cfg: GitHubConfig | None = None,
    is_final_submit: bool = False,
    annotations_dir: Path = ANNOTATIONS_DIR,
    sheet_path: Path = ANNOTATION_SHEET_PATH,
) -> dict[str, Any]:
    """Persist one member's annotations locally and (when configured) commit to GitHub.

    Always writes:
    1. `data/annotations/member_<X>.csv`
    2. Re-merged `data/annotation_sheet.csv`

    Returns a status summary dict with counts, mode, and optional commit URL.
    """
    spec = MEMBERS[member_id]
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    member_df = build_member_dataframe(base_sheet, member_id, draft, include_text=False, timestamp=now_iso)
    member_csv = dataframe_to_csv_text(member_df)
    n_labeled = int((member_df["label"] != "").sum())
    n_total = len(member_df)

    # 1. Always write member file locally
    annotations_dir.mkdir(parents=True, exist_ok=True)
    local_member_path = annotations_dir / f"member_{member_id}.csv"
    local_member_path.write_text(member_csv, encoding="utf-8-sig")

    action_label = "submit" if is_final_submit else "save"
    commit_url = ""
    synced_github = False

    if gh_cfg and gh_cfg.enabled:
        # 2a. Commit this member's isolated file first (zero cross-member conflict)
        member_msg = (
            f"annotation({member_id}): {action_label} Bluesky labels "
            f"({n_labeled}/{n_total}, {spec.start_idx + 1}-{spec.end_idx})"
        )
        member_resp = _github_put_with_retry(
            gh_cfg,
            spec.repo_rel_path,
            lambda: member_csv,
            member_msg,
        )
        commit_url = str(member_resp.get("commit", {}).get("html_url", ""))

        # 2b. Re-fetch latest files for all 4 members on each attempt and commit merged sheet
        def build_latest_merged_csv() -> str:
            all_recs: dict[str, dict[str, dict[str, str]]] = {}
            for mid in MEMBER_ORDER:
                if mid == member_id:
                    all_recs[mid] = parse_member_csv_text(member_csv, mid, base_sheet)
                else:
                    r_text, _ = github_get_file(gh_cfg, MEMBERS[mid].repo_rel_path)
                    if r_text is not None:
                        all_recs[mid] = parse_member_csv_text(r_text, mid, base_sheet)
                    elif (annotations_dir / f"member_{mid}.csv").exists():
                        l_text = (annotations_dir / f"member_{mid}.csv").read_text(encoding="utf-8-sig")
                        all_recs[mid] = parse_member_csv_text(l_text, mid, base_sheet)
                    else:
                        all_recs[mid] = {}
            merged_df = merge_annotations_into_sheet(base_sheet, all_recs)
            merged_csv = dataframe_to_csv_text(merged_df)
            sheet_path.write_text(merged_csv, encoding="utf-8-sig")
            return merged_csv

        sheet_msg = f"annotation: update merged annotation_sheet.csv after member {member_id} {action_label}"
        sheet_resp = _github_put_with_retry(
            gh_cfg,
            ANNOTATION_SHEET_REL,
            build_latest_merged_csv,
            sheet_msg,
        )
        commit_url = str(sheet_resp.get("commit", {}).get("html_url", "")) or commit_url
        synced_github = True
    else:
        # 2b (local-only). Re-merge local member files into data/annotation_sheet.csv
        all_recs = {}
        for mid in MEMBER_ORDER:
            p = annotations_dir / f"member_{mid}.csv"
            if p.exists():
                all_recs[mid] = parse_member_csv_text(p.read_text(encoding="utf-8-sig"), mid, base_sheet)
            else:
                all_recs[mid] = {}
        merged_df = merge_annotations_into_sheet(base_sheet, all_recs)
        sheet_path.write_text(dataframe_to_csv_text(merged_df), encoding="utf-8-sig")

    return {
        "member_id": member_id,
        "n_labeled": n_labeled,
        "n_total": n_total,
        "synced_github": synced_github,
        "commit_url": commit_url,
        "saved_at": now_iso,
        "local_member_path": str(local_member_path),
        "local_sheet_path": str(sheet_path),
    }


def compute_cohen_kappa(y1: list[str], y2: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa without requiring scikit-learn."""
    if len(y1) != len(y2) or len(y1) < 2:
        return None
    n = len(y1)
    categories = sorted(set(y1) | set(y2))
    p_o = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p_e = sum((y1.count(c) / n) * (y2.count(c) / n) for c in categories)
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return None
    return (p_o - p_e) / denom


def compute_agreement_summary(merged_sheet: pd.DataFrame, target_per_polarity: int = 50) -> dict[str, Any]:
    """Compute live dual-annotation agreement statistics from a merged annotation_sheet DataFrame."""
    a1 = merged_sheet["annotator_1"].map(normalize_label)
    a2 = merged_sheet["annotator_2"].map(normalize_label)
    both_mask = (a1 != "") & (a2 != "")
    filled = merged_sheet[both_mask].copy()

    n_both = int(len(filled))
    if n_both == 0:
        return {
            "n_ann1": int((a1 != "").sum()),
            "n_ann2": int((a2 != "").sum()),
            "n_double_annotated": 0,
            "n_agreements": 0,
            "agreement_rate": None,
            "cohen_kappa_3way": None,
            "cohen_kappa_binary": None,
            "n_agreed_positive": 0,
            "n_agreed_negative": 0,
            "n_agreed_exclude": 0,
            "n_disagreements": 0,
            "ready_for_pipeline": False,
            "target_per_polarity": target_per_polarity,
        }

    f1 = a1[both_mask].tolist()
    f2 = a2[both_mask].tolist()
    kappa_3way = compute_cohen_kappa(f1, f2)

    bin_pairs = [(x, y) for x, y in zip(f1, f2) if x in ("positive", "negative") and y in ("positive", "negative")]
    kappa_binary = (
        compute_cohen_kappa([x for x, _ in bin_pairs], [y for _, y in bin_pairs])
        if len(bin_pairs) >= 2
        else None
    )

    n_agree_pos = sum(1 for x, y in zip(f1, f2) if x == y == "positive")
    n_agree_neg = sum(1 for x, y in zip(f1, f2) if x == y == "negative")
    n_agree_exc = sum(1 for x, y in zip(f1, f2) if x == y == "exclude")
    n_agreements = n_agree_pos + n_agree_neg + n_agree_exc
    n_disagreements = n_both - n_agreements

    return {
        "n_ann1": int((a1 != "").sum()),
        "n_ann2": int((a2 != "").sum()),
        "n_double_annotated": n_both,
        "n_agreements": n_agreements,
        "agreement_rate": n_agreements / n_both,
        "cohen_kappa_3way": round(kappa_3way, 4) if kappa_3way is not None else None,
        "cohen_kappa_binary": round(kappa_binary, 4) if kappa_binary is not None else None,
        "n_agreed_positive": n_agree_pos,
        "n_agreed_negative": n_agree_neg,
        "n_agreed_exclude": n_agree_exc,
        "n_disagreements": n_disagreements,
        "ready_for_pipeline": n_agree_pos >= target_per_polarity and n_agree_neg >= target_per_polarity,
        "target_per_polarity": target_per_polarity,
    }
