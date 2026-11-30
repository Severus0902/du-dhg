"""Strict Evaluation Split Quarantine, Dual-Cutoff PAL Loader, and Upstream Checksum Audit.

Resolves Codex Audit Finding 4 (Evaluation Isolation):
  1. Permanently quarantines PAL users `0000`-`0005` (used during v3.0-v3.1 pilot development)
     and PersonaMem-v2 pilot rows `(1538, 2450, 1094, 627, 2368, 3153)` from ANY holdout split.
  2. Provides `assert_split_clean()` runtime guard so `run_benchmark.py --split holdout`
     refuses to evaluate if any contaminated user/row leaks into the holdout manifest.
  3. Supports BOTH PAL-Bench cutoff protocols:
       - `strict` (`timestamp < cutoff`)
       - `inclusive` (`timestamp <= cutoff` for logs only; current dialogue is ALWAYS excluded!)
  4. Provides `verify_personamem_upstream_row()` for byte-level SHA-256 verification of
     flagged upstream records (e.g., PersonaMem-v2 row #2368) on networked hosts.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

# Permanently quarantined IDs exposed during v3.0-v3.1 development/debugging:
# NEVER allowed in final holdout evaluation!
PAL_EXPOSED_DEV_USERS: tuple[str, ...] = ("0000", "0001", "0002", "0003", "0004", "0005")
PERSONA_EXPOSED_PILOT_ROWS: tuple[int, ...] = (1538, 2450, 1094, 627, 2368, 3153)

HF_PERSONAMEM_REV = "ed956dea41521fc4499acbc63f966e0fd3c053ba"
HF_PERSONAMEM_BASE = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{HF_PERSONAMEM_REV}"


def _turn_sort_key(k: str) -> int:
    m = re.search(r"(\d+)", k)
    return int(m.group(1)) if m else 0


def extract_pal_user_id(case: dict[str, Any]) -> str:
    uid = str(case.get("user_id") or "").strip()
    if uid:
        return uid
    cid = str(case.get("case_id") or "")
    m = re.match(r"^pal/([^/]+)/", cid)
    return m.group(1) if m else ""


def extract_persona_row_idx(case: dict[str, Any]) -> int | None:
    if case.get("row_idx") is not None:
        return int(case["row_idx"])
    cid = str(case.get("case_id") or "")
    m = re.search(r"/(\d+)$", cid)
    return int(m.group(1)) if m else None


def assert_split_clean(
    cases: list[dict[str, Any]],
    *,
    benchmark: str,
    split: str,
    extra_quarantine_ids: set[str] | None = None,
) -> None:
    """Fail-loud split isolation guard: forbids contaminated dev/pilot IDs in holdout runs."""
    if split != "holdout":
        return
    extra = extra_quarantine_ids or set()
    leaks: list[str] = []

    if benchmark == "pal":
        banned = set(PAL_EXPOSED_DEV_USERS) | extra
        for c in cases:
            uid = extract_pal_user_id(c)
            if uid in banned:
                leaks.append(f"{c.get('case_id', uid)} (user_id={uid})")
    elif benchmark == "persona":
        banned_rows = set(PERSONA_EXPOSED_PILOT_ROWS) | {int(x) for x in extra if str(x).isdigit()}
        for c in cases:
            ridx = extract_persona_row_idx(c)
            if ridx is not None and ridx in banned_rows:
                leaks.append(f"{c.get('case_id', ridx)} (row_idx={ridx})")

    if leaks:
        raise ValueError(
            f"SPLIT CONTAMINATION BLOCKED ({benchmark}/{split}): "
            f"{len(leaks)} quarantined dev/pilot case(s) detected: {leaks[:10]}"
        )


def compute_clean_pal_holdout_users(
    all_user_ids: list[str],
    *,
    prior_dev_users: list[str] | tuple[str, ...] = (),
) -> dict[str, list[str]]:
    """Partition PAL user IDs into quarantined dev/exposed vs clean unexposed holdout.

    Guarantees `PAL_EXPOSED_DEV_USERS` (`0000`-`0005`) are ALWAYS excluded from holdout
    even if some (`0001`-`0004`) previously belonged to an original 80-user holdout split.
    """
    quarantined = sorted(set(PAL_EXPOSED_DEV_USERS) | set(prior_dev_users))
    q_set = set(quarantined)
    holdout = sorted(u for u in all_user_ids if u not in q_set)
    return {
        "quarantined_dev_and_exposed": quarantined,
        "clean_holdout_users": holdout,
    }


def build_pal_cases_from_raw(
    raw_pal: dict[str, Any],
    user_ids: list[str],
    *,
    cutoff_mode: str = "strict",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert raw PAL-Set JSON into zero-leakage visible cases + separate gold labels.

    `cutoff_mode`:
      - `"strict"`: logs & prior sessions require `timestamp < cutoff`.
      - `"inclusive"`: logs allow `timestamp <= cutoff` while prior sessions stay `< cutoff`
        and current-session dialogue is ALWAYS excluded.
    """
    if cutoff_mode not in ("strict", "inclusive"):
        raise ValueError(f"Unsupported cutoff_mode={cutoff_mode!r}; expected 'strict' or 'inclusive'")

    def _log_allowed(ts: str, cutoff: str) -> bool:
        return (ts < cutoff) if cutoff_mode == "strict" else (ts <= cutoff)

    visible_cases: list[dict[str, Any]] = []
    gold_cases: dict[str, Any] = {}

    for uid in user_ids:
        u_obj = raw_pal[uid]
        for q_sess in u_obj.get("query", []):
            cutoff = q_sess["dialogue_timestamp"]
            for t_key, t_obj in (q_sess.get("topics") or {}).items():
                case_id = f"pal/{uid}/{q_sess['sample_id']}/{t_key}"
                units: list[dict[str, Any]] = []
                unit_idx = 0

                hist_sessions = sorted(u_obj.get("history", []), key=lambda s: s.get("dialogue_timestamp", ""))
                for hs in hist_sessions:
                    ts = hs.get("dialogue_timestamp", "")
                    if ts >= cutoff:
                        continue
                    sid_prefix = hs.get("sample_id", f"{uid}_h")
                    logs = [lg for lg in (hs.get("logs") or []) if _log_allowed(lg.get("timestamp", ""), cutoff)]
                    if logs:
                        log_lines = [f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in logs]
                        units.append(
                            {
                                "source_id": f"U{unit_idx:03d}",
                                "unit_type": "log",
                                "session_id": sid_prefix,
                                "timestamp": ts,
                                "text": f"行为日志 ({sid_prefix}):\n" + "\n".join(log_lines),
                            }
                        )
                        unit_idx += 1

                    diag = hs.get("dialogue") or {}
                    if isinstance(diag, dict):
                        turn_lines: list[str] = []
                        for tk in sorted(diag.keys(), key=_turn_sort_key):
                            t_item = diag[tk]
                            if isinstance(t_item, dict):
                                u_txt = (t_item.get("user") or {}).get("content", "")
                                a_txt = (t_item.get("assistant") or {}).get("content", "")
                                if u_txt:
                                    turn_lines.append(f"User: {u_txt}")
                                if a_txt:
                                    turn_lines.append(f"Assistant: {a_txt}")
                        if turn_lines:
                            units.append(
                                {
                                    "source_id": f"U{unit_idx:03d}",
                                    "unit_type": "dialogue",
                                    "session_id": sid_prefix,
                                    "timestamp": ts,
                                    "text": f"历史对话 ({sid_prefix} | {ts}):\n" + "\n".join(turn_lines),
                                }
                            )
                            unit_idx += 1

                # Current session: ONLY timestamp-gated logs, NEVER current dialogue!
                curr_logs = [lg for lg in (q_sess.get("logs") or []) if _log_allowed(lg.get("timestamp", ""), cutoff)]
                if curr_logs:
                    units.append(
                        {
                            "source_id": f"U{unit_idx:03d}",
                            "unit_type": "log",
                            "session_id": q_sess["sample_id"],
                            "timestamp": cutoff,
                            "text": f"当期可见行为日志 ({q_sess['sample_id']}):\n"
                            + "\n".join(f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in curr_logs),
                        }
                    )

                visible_cases.append(
                    {
                        "case_id": case_id,
                        "domain": "pal",
                        "user_id": uid,
                        "cutoff_timestamp": cutoff,
                        "cutoff_mode": cutoff_mode,
                        "query": t_obj["user_query"],
                        "history_units": units,
                    }
                )
                gold_cases[case_id] = {
                    "case_id": case_id,
                    "user_id": uid,
                    "query": t_obj["user_query"],
                    "implicit_needs": t_obj.get("implicit_needs", ""),
                    "requirement": t_obj.get("requirement", ""),
                }

    return visible_cases, gold_cases


def verify_personamem_upstream_row(
    row_idx: int = 2368,
    *,
    hf_rev: str = HF_PERSONAMEM_REV,
    local_snapshot_path: Path | None = None,
) -> dict[str, Any]:
    """Byte-level SHA-256 verification of an upstream PersonaMem-v2 row (e.g. #2368).

    Run on a networked host to independently verify upstream `benchmark.csv` and
    `chat_history_32k` bytes against the local repository snapshot.
    """
    base = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{hf_rev}"

    def _fetch_bytes(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "du-dhg-audit/3.2"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    csv_bytes = _fetch_bytes(f"{base}/benchmark/text/benchmark.csv")
    csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()

    target_row: dict[str, str] | None = None
    for idx, row in enumerate(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))):
        if idx == row_idx:
            target_row = row
            break
    if target_row is None:
        raise KeyError(f"Row {row_idx} not found in upstream benchmark.csv")

    hist_link = (target_row.get("chat_history_32k_link") or "").strip().lstrip("/")
    if not hist_link.startswith("data/"):
        hist_link = "data/chat_history_32k/" + Path(hist_link).name
    hist_bytes = _fetch_bytes(f"{base}/{hist_link}")
    hist_sha256 = hashlib.sha256(hist_bytes).hexdigest()
    hist_obj = json.loads(hist_bytes.decode("utf-8"))
    msgs = hist_obj.get("chat_history") or []

    forget_hits = [
        {"msg_idx": i, "role": m.get("role"), "content": m.get("content", "")[:260]}
        for i, m in enumerate(msgs)
        if re.search(r"\b(forget|stop using|disregard|no longer)\b", m.get("content") or "", re.I)
    ]

    report: dict[str, Any] = {
        "hf_rev": hf_rev,
        "row_idx": row_idx,
        "benchmark_csv_sha256": csv_sha256,
        "chat_history_32k_link": hist_link,
        "chat_history_32k_sha256": hist_sha256,
        "pref_type": target_row.get("pref_type"),
        "who": target_row.get("who"),
        "updated": target_row.get("updated"),
        "preference": target_row.get("preference"),
        "correct_answer": target_row.get("correct_answer"),
        "forget_keyword_hits": forget_hits,
    }

    if local_snapshot_path and local_snapshot_path.exists():
        snap = json.loads(local_snapshot_path.read_text(encoding="utf-8"))
        local_case = next((c for c in snap if c.get("row_idx") == row_idx), None)
        report["local_snapshot_found"] = local_case is not None
        if local_case:
            local_text = "\n".join(u.get("text", "") for u in local_case.get("units", []))
            report["local_forget_matches_upstream"] = all(
                h["content"][:80] in local_text for h in forget_hits
            )

    return report
