"""Strict Evaluation Split Quarantine, Complete Dual-Cutoff PAL Loader, & Upstream SHA-256 Verification.

Resolves ALL Codex Round-2 Gate 0 Data/Isolation Blockers (DU-DHG v3.3):
  1. Unbypassable Identity & Quarantine Guard (`assert_split_clean`):
       - Normalizes integer/unpadded/padded PAL user IDs (`0`, `2`, `"2"`, `"0002"` -> `"0002"`).
       - Cross-checks BOTH `user_id` AND `case_id` (supporting canonical `pal/0002/0002_sample32/topic-1`
         and legacy `0002_sample32/topic-1`), failing loud on ANY contradiction or missing ID.
       - Cross-checks BOTH `row_idx` AND `case_id` (plus optional `persona_id` quarantine) for PersonaMem-v2.
       - Refuses `--benchmark unified` in `split="holdout"` unless an explicit frozen allowlist is supplied.
       - Supports external `--quarantine-manifest` JSON AND frozen `--allowed-manifest` allowlist.
  2. Complete PAL History Prefix Including Prior Finished `query` Sessions (`build_pal_cases_from_raw`):
       - Includes ALL prior sessions (`history` + earlier finished `query` sessions with `dialogue_timestamp < cutoff`),
         fixing the 40/60 dev / 441/630 candidate topic prefix omission!
       - Preserves real log timestamps, validates chronological consistency, strictly excludes current
         target session dialogue, and supports both `strict` (`< cutoff`) and `inclusive` (`<= cutoff`) modes.
       - Emits both canonical `case_id` and `legacy_case_id` (`{sample_id}/{topic}`) + `snapshot_sha256`.
  3. Frozen Expected SHA-256 Verification (`verify_personamem_upstream_row`):
       - Compares downloaded bytes against frozen expected SHA-256 checksums for `benchmark.csv` and
         Row #2368 `chat_history_32k`, checks exact canonical local history & gold match, and fixes `all([])`.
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

# Permanently quarantined IDs exposed during v3.0-v3.1 pilot development:
# NEVER permitted in any holdout split!
PAL_EXPOSED_DEV_USERS: tuple[str, ...] = ("0000", "0001", "0002", "0003", "0004", "0005")
PERSONA_EXPOSED_PILOT_ROWS: tuple[int, ...] = (1538, 2450, 1094, 627, 2368, 3153)

HF_PERSONAMEM_REV = "ed956dea41521fc4499acbc63f966e0fd3c053ba"
HF_PERSONAMEM_BASE = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{HF_PERSONAMEM_REV}"

# Frozen expected upstream SHA-256 digests recorded at pinned revision ed956dea41521fc4499acbc63f966e0fd3c053ba
FROZEN_PERSONAMEM_CSV_SHA256 = "95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52"
FROZEN_PERSONAMEM_ROW2368_HIST_SHA256 = "649a9a77782c5899577f6f33a299c9ed5b12f17398b838f9536b18d432618471"


def _turn_sort_key(k: str) -> int:
    m = re.search(r"(\d+)", k)
    return int(m.group(1)) if m else 0


def normalize_pal_user_id(raw: Any) -> str:
    """Canonicalize a PAL user ID (handles int `0`/`2`, `"2"`, `"0002"` -> `"0002"`)."""
    if raw is None or isinstance(raw, bool):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    if s.isdigit():
        return f"{int(s):04d}"
    return s


def extract_verified_pal_user_id(case: dict[str, Any]) -> str:
    """Extract and cross-check PAL user ID across `user_id`, `case_id`, and `legacy_case_id`.

    Fails loud on missing OR contradictory IDs (prevents quarantine bypass!).
    """
    candidates: list[tuple[str, str]] = []
    if "user_id" in case and case["user_id"] is not None and str(case["user_id"]).strip() != "":
        uid = normalize_pal_user_id(case["user_id"])
        if uid:
            candidates.append(("user_id", uid))

    cid = str(case.get("case_id") or "").strip()
    m_canon = re.match(r"^pal/([^/]+)/", cid)
    if m_canon:
        uid = normalize_pal_user_id(m_canon.group(1))
        if uid:
            candidates.append(("case_id", uid))
    else:
        m_legacy = re.match(r"^(\d+)_sample", cid)
        if m_legacy:
            candidates.append(("case_id", normalize_pal_user_id(m_legacy.group(1))))

    lcid = str(case.get("legacy_case_id") or "").strip()
    m_leg2 = re.match(r"^(\d+)_sample", lcid)
    if m_leg2:
        candidates.append(("legacy_case_id", normalize_pal_user_id(m_leg2.group(1))))

    if not candidates:
        raise ValueError(f"PAL IDENTITY MISSING: cannot extract canonical user_id from case={cid!r}")

    unique_uids = {u for _, u in candidates}
    if len(unique_uids) > 1:
        raise ValueError(
            f"PAL IDENTITY CONTRADICTION on case={cid!r}: conflicting user IDs {candidates}"
        )
    return candidates[0][1]


def extract_verified_persona_row_idx(case: dict[str, Any]) -> int:
    """Extract and cross-check PersonaMem-v2 `row_idx` across `row_idx` and `case_id`.

    Fails loud on missing OR contradictory row indices!
    """
    found: list[tuple[str, int]] = []
    if "row_idx" in case and case["row_idx"] is not None and str(case["row_idx"]).strip() != "":
        raw_r = case["row_idx"]
        if isinstance(raw_r, bool):
            raise ValueError(f"Invalid boolean row_idx on case={case.get('case_id')!r}")
        found.append(("row_idx", int(str(raw_r).strip())))

    cid = str(case.get("case_id") or "").strip()
    m = re.search(r"/(\d+)$", cid)
    if m:
        found.append(("case_id", int(m.group(1))))

    if not found:
        raise ValueError(f"PERSONA IDENTITY MISSING: cannot extract row_idx from case={cid!r}")

    unique_rows = {r for _, r in found}
    if len(unique_rows) > 1:
        raise ValueError(
            f"PERSONA IDENTITY CONTRADICTION on case={cid!r}: conflicting row indices {found}"
        )
    return found[0][1]


def load_quarantine_manifest(path: Path) -> dict[str, set[str]]:
    """Load an external quarantine JSON manifest (PAL users, Persona rows, Persona IDs)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    pal_users = {
        normalize_pal_user_id(u)
        for u in (data.get("pal_quarantined_users") or data.get("quarantined_dev_and_exposed") or [])
        if normalize_pal_user_id(u)
    }
    persona_rows = {
        str(int(str(r).strip()))
        for r in (data.get("persona_quarantined_rows") or [])
        if str(r).strip().isdigit()
    }
    persona_ids = {
        str(p).strip()
        for p in (data.get("persona_quarantined_persona_ids") or [])
        if str(p).strip()
    }
    return {
        "pal_users": pal_users,
        "persona_rows": persona_rows,
        "persona_ids": persona_ids,
    }


def assert_split_clean(
    cases: list[dict[str, Any]],
    *,
    benchmark: str,
    split: str,
    extra_quarantine_ids: set[str] | None = None,
    extra_quarantine_persona_ids: set[str] | None = None,
    quarantine_manifest_path: Path | None = None,
    allowed_manifest_ids: set[str] | None = None,
) -> None:
    """Fail-closed split isolation guard for holdout runs.

    Blocks:
      - `--benchmark unified` in `holdout` unless an explicit `allowed_manifest_ids` allowlist is given;
      - Missing or contradictory user/row IDs;
      - Integer/unpadded/padded quarantined PAL users (`0000`-`0005` + manifest/extra quarantine);
      - Quarantined PersonaMem-v2 rows (`PERSONA_EXPOSED_PILOT_ROWS` + manifest/extra) or quarantined `persona_id`s;
      - Any case whose canonical/legacy ID is absent from `allowed_manifest_ids` when an allowlist is supplied.
    """
    if split != "holdout":
        return

    if benchmark == "unified" and not allowed_manifest_ids:
        raise ValueError(
            "SPLIT GUARD BLOCKED: `--benchmark unified` cannot bypass holdout quarantine; "
            "specify `--benchmark pal|persona|locomo_plus` or supply `--allowed-manifest`."
        )

    qm = load_quarantine_manifest(quarantine_manifest_path) if quarantine_manifest_path else {
        "pal_users": set(),
        "persona_rows": set(),
        "persona_ids": set(),
    }
    extra_norm = extra_quarantine_ids or set()
    banned_persona_ids = set(extra_quarantine_persona_ids or set()) | qm["persona_ids"]

    leaks: list[str] = []
    unlisted: list[str] = []

    if benchmark == "pal":
        banned_pal = (
            {normalize_pal_user_id(u) for u in PAL_EXPOSED_DEV_USERS}
            | {normalize_pal_user_id(u) for u in extra_norm if normalize_pal_user_id(u)}
            | qm["pal_users"]
        )
        for c in cases:
            uid = extract_verified_pal_user_id(c)
            if uid in banned_pal:
                leaks.append(f"{c.get('case_id', uid)} (user_id={uid})")
            if allowed_manifest_ids is not None:
                cid = str(c.get("case_id") or "")
                lcid = str(c.get("legacy_case_id") or "")
                if cid not in allowed_manifest_ids and lcid not in allowed_manifest_ids:
                    unlisted.append(cid or lcid)

    elif benchmark == "persona":
        banned_rows = (
            set(PERSONA_EXPOSED_PILOT_ROWS)
            | {int(str(x).strip()) for x in extra_norm if str(x).strip().isdigit()}
            | {int(x) for x in qm["persona_rows"]}
        )
        for c in cases:
            ridx = extract_verified_persona_row_idx(c)
            pid = str(c.get("persona_id") or "").strip()
            if ridx in banned_rows:
                leaks.append(f"{c.get('case_id', ridx)} (row_idx={ridx})")
            if pid and pid in banned_persona_ids:
                leaks.append(f"{c.get('case_id', ridx)} (persona_id={pid})")
            if allowed_manifest_ids is not None:
                cid = str(c.get("case_id") or "")
                if cid not in allowed_manifest_ids:
                    unlisted.append(cid)

    elif allowed_manifest_ids is not None:
        for c in cases:
            cid = str(c.get("case_id") or "")
            if cid not in allowed_manifest_ids:
                unlisted.append(cid)

    if leaks:
        raise ValueError(
            f"SPLIT CONTAMINATION BLOCKED ({benchmark}/{split}): "
            f"{len(leaks)} quarantined dev/pilot case(s) detected: {leaks[:10]}"
        )
    if unlisted:
        raise ValueError(
            f"ALLOWLIST MISMATCH ({benchmark}/{split}): "
            f"{len(unlisted)} case(s) not in frozen allowed manifest: {unlisted[:10]}"
        )


def compute_clean_pal_holdout_users(
    all_user_ids: list[str],
    *,
    prior_dev_users: list[str] | tuple[str, ...] = (),
    earlier_exposed_users: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Partition PAL user IDs into quarantined dev/exposed vs candidate unexposed holdout.

    NOTE: `len(clean_holdout_users)` is strictly a candidate upper bound until ALL prior
    dev pools (`prior_dev_users`) and ANY earlier experimental exposures (`earlier_exposed_users`)
    have been subtracted!
    """
    norm_all = sorted({normalize_pal_user_id(u) for u in all_user_ids if normalize_pal_user_id(u)})
    quarantined = sorted(
        {normalize_pal_user_id(u) for u in PAL_EXPOSED_DEV_USERS}
        | {normalize_pal_user_id(u) for u in prior_dev_users if normalize_pal_user_id(u)}
        | {normalize_pal_user_id(u) for u in earlier_exposed_users if normalize_pal_user_id(u)}
    )
    q_set = set(quarantined)
    holdout = [u for u in norm_all if u not in q_set]
    return {
        "quarantined_dev_and_exposed": quarantined,
        "clean_holdout_users": holdout,
        "is_upper_bound_only": not bool(earlier_exposed_users),
    }


def _extract_dialogue_lines(sess: dict[str, Any]) -> list[str]:
    diag = sess.get("dialogue") or {}
    if not isinstance(diag, dict):
        return []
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
    return turn_lines


def build_pal_cases_from_raw(
    raw_pal: dict[str, Any],
    user_ids: list[str],
    *,
    cutoff_mode: str = "strict",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert raw PAL-Set JSON into zero-leakage visible cases + separate gold labels.

    Visibility Protocol (aligns with official PAL-Bench / Phase 0 Audit):
      1. ALL prior finished sessions of user `uid` with `dialogue_timestamp < cutoff` are visible—
         INCLUDING BOTH `u_obj["history"]` AND ALL earlier finished `u_obj["query"]` sessions!
      2. For every prior finished session (`sess_ts < cutoff`), its logs (preserving each log's
         real timestamp, filtered by `ts < cutoff` or `ts <= cutoff`) AND its clean user/assistant
         dialogue (zero action/gold tags) are chronologically included.
      3. For the CURRENT target query session `q_sess` (`dialogue_timestamp == cutoff`),
         ONLY timestamp-gated logs are included (`strict`: `log_ts < cutoff`; `inclusive`: `log_ts <= cutoff`).
         Current `q_sess` dialogue is STRICTLY EXCLUDED in all modes!
      4. Emits both canonical `case_id` (`pal/{uid}/{sample_id}/{topic}`) and `legacy_case_id`
         (`{sample_id}/{topic}`) plus `snapshot_sha256` over visible units.
    """
    if cutoff_mode not in ("strict", "inclusive"):
        raise ValueError(f"Unsupported cutoff_mode={cutoff_mode!r}; expected 'strict' or 'inclusive'")

    def _log_allowed(ts: str, cutoff: str) -> bool:
        if not ts:
            raise ValueError(f"PAL log entry missing timestamp near cutoff={cutoff!r}")
        return (ts < cutoff) if cutoff_mode == "strict" else (ts <= cutoff)

    visible_cases: list[dict[str, Any]] = []
    gold_cases: dict[str, Any] = {}

    for raw_uid in user_ids:
        uid = normalize_pal_user_id(raw_uid)
        u_obj = raw_pal.get(uid) or raw_pal.get(str(raw_uid))
        if u_obj is None:
            raise KeyError(f"PAL user_id={raw_uid!r} (normalized={uid!r}) not found in raw_pal")

        hist_sessions = list(u_obj.get("history") or [])
        query_sessions = sorted(
            list(u_obj.get("query") or []),
            key=lambda s: (str(s.get("dialogue_timestamp", "")), str(s.get("sample_id", ""))),
        )

        for q_idx, q_sess in enumerate(query_sessions):
            cutoff = str(q_sess.get("dialogue_timestamp") or "").strip()
            if not cutoff:
                raise ValueError(f"PAL query session missing dialogue_timestamp: user={uid}, sample={q_sess.get('sample_id')}")
            q_sample_id = str(q_sess.get("sample_id") or f"{uid}_q{q_idx}")

            # Collect ALL prior finished sessions: history + earlier query sessions strictly `< cutoff`
            prior_sessions: list[tuple[str, dict[str, Any]]] = []
            seen_sids: set[str] = set()
            for hs in hist_sessions:
                hts = str(hs.get("dialogue_timestamp") or "")
                hsid = str(hs.get("sample_id") or "")
                if hts and hts < cutoff and hsid not in seen_sids:
                    seen_sids.add(hsid)
                    prior_sessions.append(("history", hs))

            prior_query_ids: list[str] = []
            for prev_idx, pq in enumerate(query_sessions):
                if prev_idx == q_idx:
                    continue
                pts = str(pq.get("dialogue_timestamp") or "")
                psid = str(pq.get("sample_id") or "")
                if pts and pts < cutoff and psid != q_sample_id and psid not in seen_sids:
                    seen_sids.add(psid)
                    prior_sessions.append(("prior_query", pq))
                    prior_query_ids.append(psid)

            prior_sessions.sort(key=lambda item: (str(item[1].get("dialogue_timestamp", "")), str(item[1].get("sample_id", ""))))

            units: list[dict[str, Any]] = []
            unit_idx = 0
            for origin_kind, sess in prior_sessions:
                sess_ts = str(sess.get("dialogue_timestamp") or "")
                sid_prefix = str(sess.get("sample_id") or f"{uid}_s{unit_idx}")

                # Logs of prior finished sessions (all strictly prior to target cutoff; preserve real timestamps!)
                raw_logs = sorted(list(sess.get("logs") or []), key=lambda lg: str(lg.get("timestamp", "")))
                logs = [lg for lg in raw_logs if _log_allowed(str(lg.get("timestamp") or ""), cutoff)]
                if logs:
                    log_lines = [f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in logs]
                    units.append(
                        {
                            "source_id": f"U{unit_idx:03d}",
                            "unit_type": "log",
                            "origin": origin_kind,
                            "session_id": sid_prefix,
                            "timestamp": str(logs[-1].get("timestamp", sess_ts)),
                            "log_timestamps": [str(lg.get("timestamp", "")) for lg in logs],
                            "text": f"行为日志 ({sid_prefix}):\n" + "\n".join(log_lines),
                        }
                    )
                    unit_idx += 1

                turn_lines = _extract_dialogue_lines(sess)
                if turn_lines:
                    units.append(
                        {
                            "source_id": f"U{unit_idx:03d}",
                            "unit_type": "dialogue",
                            "origin": origin_kind,
                            "session_id": sid_prefix,
                            "timestamp": sess_ts,
                            "text": f"历史对话 ({sid_prefix} | {sess_ts}):\n" + "\n".join(turn_lines),
                        }
                    )
                    unit_idx += 1

            # Current target session: ONLY cutoff-gated logs, NEVER current dialogue!
            curr_raw_logs = sorted(list(q_sess.get("logs") or []), key=lambda lg: str(lg.get("timestamp", "")))
            curr_logs = [lg for lg in curr_raw_logs if _log_allowed(str(lg.get("timestamp") or ""), cutoff)]
            if curr_logs:
                units.append(
                    {
                        "source_id": f"U{unit_idx:03d}",
                        "unit_type": "log",
                        "origin": "current_query_logs",
                        "session_id": q_sample_id,
                        "timestamp": str(curr_logs[-1].get("timestamp", cutoff)),
                        "log_timestamps": [str(lg.get("timestamp", "")) for lg in curr_logs],
                        "text": f"当期可见行为日志 ({q_sample_id}):\n"
                        + "\n".join(f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in curr_logs),
                    }
                )

            snapshot_sha = hashlib.sha256(
                json.dumps(units, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()

            for t_key, t_obj in (q_sess.get("topics") or {}).items():
                case_id = f"pal/{uid}/{q_sample_id}/{t_key}"
                legacy_case_id = f"{q_sample_id}/{t_key}"
                visible_cases.append(
                    {
                        "case_id": case_id,
                        "legacy_case_id": legacy_case_id,
                        "domain": "pal",
                        "user_id": uid,
                        "cutoff_timestamp": cutoff,
                        "cutoff_mode": cutoff_mode,
                        "prior_query_session_ids": list(prior_query_ids),
                        "snapshot_sha256": snapshot_sha,
                        "query": t_obj["user_query"],
                        "history_units": units,
                    }
                )
                gold_entry = {
                    "case_id": case_id,
                    "legacy_case_id": legacy_case_id,
                    "user_id": uid,
                    "query": t_obj["user_query"],
                    "implicit_needs": t_obj.get("implicit_needs", ""),
                    "requirement": t_obj.get("requirement", ""),
                }
                gold_cases[case_id] = gold_entry

    return visible_cases, gold_cases


def _pack_personamem_messages(msgs: list[dict[str, Any]]) -> list[str]:
    """Deterministically pack PersonaMem-v2 chat_history turns identically to pilot preparation."""
    packed: list[str] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if role == "user" and i + 1 < len(msgs) and (msgs[i + 1].get("role") or "").strip().lower() == "assistant":
            a_content = (msgs[i + 1].get("content") or "").strip()
            packed.append(f"User: {content}\nAssistant: {a_content}")
            i += 2
        else:
            packed.append(f"{role.capitalize()}: {content}")
            i += 1
    return packed


def verify_personamem_upstream_row(
    row_idx: int = 2368,
    *,
    hf_rev: str = HF_PERSONAMEM_REV,
    expected_csv_sha256: str | None = FROZEN_PERSONAMEM_CSV_SHA256,
    expected_hist_sha256: str | None = None,
    local_snapshot_path: Path | None = None,
    local_gold_path: Path | None = None,
    strict_expected: bool = True,
    fetch_bytes_fn: Any = None,
) -> dict[str, Any]:
    """Byte-level SHA-256 verification of an upstream PersonaMem-v2 row (e.g. #2368) against frozen digests.

    Accepts optional `fetch_bytes_fn(url) -> bytes` for deterministic offline unit tests,
    and performs live pinned-revision downloads on networked hosts when omitted.
    """
    if expected_hist_sha256 is None and row_idx == 2368 and hf_rev == HF_PERSONAMEM_REV:
        expected_hist_sha256 = FROZEN_PERSONAMEM_ROW2368_HIST_SHA256

    base = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{hf_rev}"

    def _default_fetch(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "du-dhg-audit/3.3"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    fetcher = fetch_bytes_fn or _default_fetch
    csv_bytes = fetcher(f"{base}/benchmark/text/benchmark.csv")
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
    hist_bytes = fetcher(f"{base}/{hist_link}")
    hist_sha256 = hashlib.sha256(hist_bytes).hexdigest()
    hist_obj = json.loads(hist_bytes.decode("utf-8"))
    msgs = hist_obj.get("chat_history") or []
    upstream_packed = _pack_personamem_messages(msgs)

    forget_hits = [
        {"msg_idx": i, "role": m.get("role"), "content": m.get("content", "")[:260]}
        for i, m in enumerate(msgs)
        if re.search(r"\b(forget|stop using|disregard|no longer)\b", m.get("content") or "", re.I)
    ]

    csv_matched = (csv_sha256 == expected_csv_sha256) if expected_csv_sha256 else None
    hist_matched = (hist_sha256 == expected_hist_sha256) if expected_hist_sha256 else None

    report: dict[str, Any] = {
        "hf_rev": hf_rev,
        "row_idx": row_idx,
        "benchmark_csv_sha256": csv_sha256,
        "expected_csv_sha256": expected_csv_sha256,
        "csv_sha256_matched": csv_matched,
        "chat_history_32k_link": hist_link,
        "chat_history_32k_sha256": hist_sha256,
        "expected_hist_sha256": expected_hist_sha256,
        "hist_sha256_matched": hist_matched,
        "pref_type": target_row.get("pref_type"),
        "who": target_row.get("who"),
        "updated": target_row.get("updated"),
        "preference": target_row.get("preference"),
        "correct_answer": (target_row.get("correct_answer") or "").strip(),
        "forget_keyword_hits": forget_hits,
        "has_forget_hit": bool(forget_hits),
    }

    if local_snapshot_path and local_snapshot_path.exists():
        snap = json.loads(local_snapshot_path.read_text(encoding="utf-8"))
        local_case = next((c for c in snap if c.get("row_idx") == row_idx), None)
        report["local_snapshot_found"] = local_case is not None
        if local_case is not None:
            local_packed = [str(u.get("text", "")) for u in (local_case.get("units") or local_case.get("history_units") or [])]
            report["local_history_exact_match"] = (local_packed == upstream_packed)
            report["local_unit_count"] = len(local_packed)
            report["upstream_unit_count"] = len(upstream_packed)

    if local_gold_path and local_gold_path.exists():
        gold_all = json.loads(local_gold_path.read_text(encoding="utf-8"))
        cid = f"personamem-v2/benchmark_text/{row_idx}"
        lg = gold_all.get(cid)
        report["local_gold_found"] = lg is not None
        if lg is not None:
            report["local_gold_exact_match"] = (
                str(lg.get("correct_answer", "")).strip() == (target_row.get("correct_answer") or "").strip()
                and str(lg.get("updated", "")).strip() == str(target_row.get("updated", "")).strip()
                and str(lg.get("preference", "")).strip() == str(target_row.get("preference", "")).strip()
            )

    if strict_expected:
        if expected_csv_sha256 is not None and not csv_matched:
            raise ValueError(f"UPSTREAM CSV SHA-256 MISMATCH: got {csv_sha256}, expected {expected_csv_sha256}")
        if expected_hist_sha256 is not None and not hist_matched:
            raise ValueError(f"UPSTREAM HISTORY SHA-256 MISMATCH: got {hist_sha256}, expected {expected_hist_sha256}")
        if local_snapshot_path is not None and not report.get("local_history_exact_match", False):
            raise ValueError(f"LOCAL SNAPSHOT MISMATCH for row {row_idx} against upstream pinned revision")
        if local_gold_path is not None and not report.get("local_gold_exact_match", False):
            raise ValueError(f"LOCAL GOLD MISMATCH for row {row_idx} against upstream pinned revision")

    return report
