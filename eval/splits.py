"""Strict Evaluation Split Quarantine, Exact Datetime Dual-Cutoff PAL Loader, & Upstream SHA-256 Verification.

Resolves ALL Codex Round-3 Gate 0 Data/Isolation Blockers (DU-DHG v3.4):
  1. Exact Datetime Comparison (`parse_pal_timestamp`):
       Parses both `YYYY-MM-DD HH:MM` (e.g., `2024-12-28 18:00`) and `YYYY-MM-DD HH:MM:SS`
       (e.g., `2024-12-28 18:00:00`) into canonical `datetime` objects so identical instants
       are NEVER misordered by ASCII string comparison (`strict` strictly excludes equal-time logs;
       `inclusive` includes equal-time logs while strictly excluding current dialogue!).
  2. Unbypassable Identity, Alias, & Allowlist Quarantine (`extract_verified_pal_identity`, `assert_split_clean`):
       - Cross-checks FULL `(user_id, sample_id, topic)` between canonical `case_id` and `legacy_case_id`
         (blocks borrowing another allowed `legacy_case_id` under the same `user_id`!).
       - Even when `--benchmark unified` is supplied with `--allowed-manifest`, infers the true
         benchmark per case and ALWAYS runs PAL/Persona permanent quarantine BEFORE allowlist checks
         (adding `pal/0002/...` to an allowlist can NEVER bypass permanent quarantine!).
  3. Shared Canonical Snapshot Hash (`compute_units_snapshot_sha256`):
       Single deterministic SHA-256 definition shared by PAL loader and runner integrity verification.
  4. Frozen Expected SHA-256 Verification (`verify_personamem_upstream_row`):
       Compares downloaded bytes against frozen expected SHA-256 digests and exact local history/gold.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

# Permanently quarantined IDs exposed during v3.0-v3.1 pilot development:
# NEVER permitted in any holdout split—even if listed in an external allowlist!
PAL_EXPOSED_DEV_USERS: tuple[str, ...] = ("0000", "0001", "0002", "0003", "0004", "0005")
PERSONA_EXPOSED_PILOT_ROWS: tuple[int, ...] = (1538, 2450, 1094, 627, 2368, 3153)

HF_PERSONAMEM_REV = "ed956dea41521fc4499acbc63f966e0fd3c053ba"
HF_PERSONAMEM_BASE = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{HF_PERSONAMEM_REV}"

FROZEN_PERSONAMEM_CSV_SHA256 = "95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52"
FROZEN_PERSONAMEM_ROW2368_HIST_SHA256 = "649a9a77782c5899577f6f33a299c9ed5b12f17398b838f9536b18d432618471"


def _turn_sort_key(k: str) -> int:
    m = re.search(r"(\d+)", k)
    return int(m.group(1)) if m else 0


def parse_pal_timestamp(ts: Any) -> datetime:
    """Parse PAL timestamps into exact naive `datetime` objects for lossless temporal comparisons.

    Correctly equates `2024-12-28 18:00` with `2024-12-28 18:00:00` (fixing ASCII prefix drift!).
    Raises `ValueError` on empty or malformed timestamps.
    """
    if ts is None or isinstance(ts, bool):
        raise ValueError(f"Invalid empty/boolean PAL timestamp: {ts!r}")
    s = str(ts).strip()
    if not s:
        raise ValueError("Empty PAL timestamp string")
    # Normalize trailing Z and slashes
    norm = s.replace("/", "-")
    if norm.endswith("Z"):
        norm = norm[:-1]
    try:
        dt = datetime.fromisoformat(norm)
        return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(norm, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unparseable PAL timestamp: {ts!r}")


def compute_units_snapshot_sha256(units: list[dict[str, Any]]) -> str:
    """Canonical SHA-256 hash over a case's visible history units (shared by loader & runner)."""
    return hashlib.sha256(
        json.dumps(units, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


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


def extract_verified_pal_identity(case: dict[str, Any]) -> dict[str, str]:
    """Extract and strictly cross-check FULL PAL `(user_id, sample_id, topic, canonical_id, legacy_id)`.

    Fails loud on:
      - missing identity;
      - conflicting `user_id` across `user_id`, `case_id`, `legacy_case_id`;
      - conflicting `(sample_id, topic)` between `case_id` and `legacy_case_id`!
    """
    uid_sources: list[tuple[str, str]] = []
    if "user_id" in case and case["user_id"] is not None and str(case["user_id"]).strip() != "":
        uid = normalize_pal_user_id(case["user_id"])
        if uid:
            uid_sources.append(("user_id", uid))

    cid = str(case.get("case_id") or "").strip()
    lcid = str(case.get("legacy_case_id") or "").strip()

    canon_sample_topic: tuple[str, str] | None = None
    legacy_sample_topic: tuple[str, str] | None = None

    m_canon = re.match(r"^pal/([^/]+)/([^/]+)/([^/]+)$", cid)
    if m_canon:
        uid_c = normalize_pal_user_id(m_canon.group(1))
        if uid_c:
            uid_sources.append(("case_id", uid_c))
        canon_sample_topic = (m_canon.group(2), m_canon.group(3))
        m_sp = re.match(r"^(\d+)_sample", m_canon.group(2))
        if m_sp:
            uid_sources.append(("case_id_sample_prefix", normalize_pal_user_id(m_sp.group(1))))
    else:
        m_canon_uid = re.match(r"^pal/([^/]+)/", cid)
        if m_canon_uid:
            uid_sources.append(("case_id", normalize_pal_user_id(m_canon_uid.group(1))))
        else:
            m_leg_cid = re.match(r"^((\d+)_sample[^/]*)/([^/]+)$", cid)
            if m_leg_cid:
                uid_sources.append(("case_id", normalize_pal_user_id(m_leg_cid.group(2))))
                canon_sample_topic = (m_leg_cid.group(1), m_leg_cid.group(3))

    if lcid:
        m_leg = re.match(r"^([^/]+)/([^/]+)$", lcid)
        if not m_leg:
            raise ValueError(f"PAL MALFORMED legacy_case_id={lcid!r} on case={cid!r}")
        legacy_sample_topic = (m_leg.group(1), m_leg.group(2))
        m_lp = re.match(r"^(\d+)_sample", m_leg.group(1))
        if m_lp:
            uid_sources.append(("legacy_case_id", normalize_pal_user_id(m_lp.group(1))))

    if not uid_sources:
        raise ValueError(f"PAL IDENTITY MISSING: cannot extract canonical user_id from case={cid!r}")

    unique_uids = {u for _, u in uid_sources}
    if len(unique_uids) > 1:
        raise ValueError(f"PAL IDENTITY CONTRADICTION on case={cid!r}: conflicting user IDs {uid_sources}")

    if canon_sample_topic and legacy_sample_topic and canon_sample_topic != legacy_sample_topic:
        raise ValueError(
            f"PAL LEGACY_CASE_ID MISMATCH on case={cid!r}: "
            f"case_id has {canon_sample_topic} vs legacy_case_id has {legacy_sample_topic}"
        )

    uid = uid_sources[0][1]
    st = canon_sample_topic or legacy_sample_topic
    sample_id = st[0] if st else ""
    topic_id = st[1] if st else ""
    canonical_id = f"pal/{uid}/{sample_id}/{topic_id}" if (sample_id and topic_id) else cid
    expected_legacy = f"{sample_id}/{topic_id}" if (sample_id and topic_id) else lcid

    return {
        "user_id": uid,
        "sample_id": sample_id,
        "topic_id": topic_id,
        "canonical_id": canonical_id,
        "legacy_id": expected_legacy,
    }


def extract_verified_pal_user_id(case: dict[str, Any]) -> str:
    return extract_verified_pal_identity(case)["user_id"]


def extract_verified_persona_row_idx(case: dict[str, Any]) -> int:
    """Extract and cross-check PersonaMem-v2 `row_idx` across `row_idx` and `case_id`."""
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


def _infer_case_benchmark(case: dict[str, Any], declared_benchmark: str) -> str:
    """Detect actual benchmark from case structure even when `--benchmark unified` is passed."""
    if declared_benchmark in ("pal", "persona", "locomo_plus"):
        return declared_benchmark
    cid = str(case.get("case_id") or "").strip().lower()
    dom = str(case.get("domain") or "").strip().lower()
    if cid.startswith("pal/") or re.match(r"^\d+_sample", cid) or dom == "pal" or "user_id" in case:
        return "pal"
    if cid.startswith("personamem") or dom == "persona" or "row_idx" in case:
        return "persona"
    return declared_benchmark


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

    Unbypassable guarantees:
      1. Refuses `--benchmark unified` without an explicit frozen `allowed_manifest_ids`.
      2. Even WITH `allowed_manifest_ids`, infers each case's real benchmark (PAL / Persona)
         and ALWAYS enforces permanent quarantine BEFORE checking allowlist membership!
      3. Verifies FULL `(user_id, sample_id, topic)` agreement between `case_id` and `legacy_case_id`
         so an unlisted case can NEVER piggyback on another allowed `legacy_case_id` under the same UID!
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
    banned_pal = (
        {normalize_pal_user_id(u) for u in PAL_EXPOSED_DEV_USERS}
        | {normalize_pal_user_id(u) for u in extra_norm if normalize_pal_user_id(u)}
        | qm["pal_users"]
    )
    banned_persona_rows = (
        set(PERSONA_EXPOSED_PILOT_ROWS)
        | {int(str(x).strip()) for x in extra_norm if str(x).strip().isdigit()}
        | {int(x) for x in qm["persona_rows"]}
    )

    leaks: list[str] = []
    unlisted: list[str] = []

    for c in cases:
        eff_bench = _infer_case_benchmark(c, benchmark)
        if eff_bench == "pal":
            ident = extract_verified_pal_identity(c)
            uid = ident["user_id"]
            if uid in banned_pal:
                leaks.append(f"{c.get('case_id', uid)} (user_id={uid})")
            if allowed_manifest_ids is not None:
                # Only permit exact match on THIS verified case's canonical ID or exact matching legacy ID!
                if (
                    ident["canonical_id"] not in allowed_manifest_ids
                    and (not ident["legacy_id"] or ident["legacy_id"] not in allowed_manifest_ids)
                ):
                    unlisted.append(ident["canonical_id"])
        elif eff_bench == "persona":
            ridx = extract_verified_persona_row_idx(c)
            pid = str(c.get("persona_id") or "").strip()
            if ridx in banned_persona_rows:
                leaks.append(f"{c.get('case_id', ridx)} (row_idx={ridx})")
            if pid and pid in banned_persona_ids:
                leaks.append(f"{c.get('case_id', ridx)} (persona_id={pid})")
            if allowed_manifest_ids is not None:
                cid = str(c.get("case_id") or "")
                if cid not in allowed_manifest_ids:
                    unlisted.append(cid)
        elif allowed_manifest_ids is not None:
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

    Exact Datetime Visibility Protocol (v3.4):
      1. ALL comparisons use `parse_pal_timestamp()` (`datetime` objects), NOT raw string comparison—
         so `2024-12-28 18:00` equals `2024-12-28 18:00:00`!
      2. ALL prior finished sessions (`history` + earlier `query` sessions with `sess_dt < cutoff_dt`)
         are visible in chronological order (clean user/assistant dialogues + logs).
      3. Current target query session `q_sess` includes ONLY cutoff-gated logs:
           - `strict`: `log_dt < cutoff_dt` (strictly excludes equal-timestamp logs!)
           - `inclusive`: `log_dt <= cutoff_dt` (includes equal-timestamp logs!)
         Current target `q_sess` dialogue is STRICTLY EXCLUDED in all modes!
      4. Emits canonical `case_id`, `legacy_case_id`, `prior_query_session_ids`, and `snapshot_sha256`.
    """
    if cutoff_mode not in ("strict", "inclusive"):
        raise ValueError(f"Unsupported cutoff_mode={cutoff_mode!r}; expected 'strict' or 'inclusive'")

    def _log_allowed(ts_raw: Any, cutoff_dt: datetime) -> bool:
        log_dt = parse_pal_timestamp(ts_raw)
        return (log_dt < cutoff_dt) if cutoff_mode == "strict" else (log_dt <= cutoff_dt)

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
            key=lambda s: (parse_pal_timestamp(s.get("dialogue_timestamp")), str(s.get("sample_id", ""))),
        )

        for q_idx, q_sess in enumerate(query_sessions):
            cutoff_str = str(q_sess.get("dialogue_timestamp") or "").strip()
            cutoff_dt = parse_pal_timestamp(cutoff_str)
            q_sample_id = str(q_sess.get("sample_id") or f"{uid}_q{q_idx}")

            # Collect ALL prior finished sessions: history + earlier query sessions strictly `< cutoff_dt`
            prior_sessions: list[tuple[str, datetime, dict[str, Any]]] = []
            seen_sids: set[str] = set()
            for hs in hist_sessions:
                h_dt = parse_pal_timestamp(hs.get("dialogue_timestamp"))
                hsid = str(hs.get("sample_id") or "")
                if h_dt < cutoff_dt and hsid not in seen_sids:
                    seen_sids.add(hsid)
                    prior_sessions.append(("history", h_dt, hs))

            prior_query_ids: list[str] = []
            for prev_idx, pq in enumerate(query_sessions):
                if prev_idx == q_idx:
                    continue
                p_dt = parse_pal_timestamp(pq.get("dialogue_timestamp"))
                psid = str(pq.get("sample_id") or "")
                if p_dt < cutoff_dt and psid != q_sample_id and psid not in seen_sids:
                    seen_sids.add(psid)
                    prior_sessions.append(("prior_query", p_dt, pq))
                    prior_query_ids.append(psid)

            prior_sessions.sort(key=lambda item: (item[1], str(item[2].get("sample_id", ""))))

            units: list[dict[str, Any]] = []
            unit_idx = 0
            for origin_kind, sess_dt, sess in prior_sessions:
                sess_ts = str(sess.get("dialogue_timestamp") or "")
                sid_prefix = str(sess.get("sample_id") or f"{uid}_s{unit_idx}")

                raw_logs = sorted(
                    list(sess.get("logs") or []),
                    key=lambda lg: parse_pal_timestamp(lg.get("timestamp")),
                )
                logs = [lg for lg in raw_logs if _log_allowed(lg.get("timestamp"), cutoff_dt)]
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

            # Current target session: ONLY exact-datetime cutoff-gated logs, NEVER current dialogue!
            curr_raw_logs = sorted(
                list(q_sess.get("logs") or []),
                key=lambda lg: parse_pal_timestamp(lg.get("timestamp")),
            )
            curr_logs = [lg for lg in curr_raw_logs if _log_allowed(lg.get("timestamp"), cutoff_dt)]
            if curr_logs:
                units.append(
                    {
                        "source_id": f"U{unit_idx:03d}",
                        "unit_type": "log",
                        "origin": "current_query_logs",
                        "session_id": q_sample_id,
                        "timestamp": str(curr_logs[-1].get("timestamp", cutoff_str)),
                        "log_timestamps": [str(lg.get("timestamp", "")) for lg in curr_logs],
                        "text": f"当期可见行为日志 ({q_sample_id}):\n"
                        + "\n".join(f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in curr_logs),
                    }
                )

            snapshot_sha = compute_units_snapshot_sha256(units)

            for t_key, t_obj in (q_sess.get("topics") or {}).items():
                case_id = f"pal/{uid}/{q_sample_id}/{t_key}"
                legacy_case_id = f"{q_sample_id}/{t_key}"
                visible_cases.append(
                    {
                        "case_id": case_id,
                        "legacy_case_id": legacy_case_id,
                        "domain": "pal",
                        "user_id": uid,
                        "cutoff_timestamp": cutoff_str,
                        "cutoff_mode": cutoff_mode,
                        "prior_query_session_ids": list(prior_query_ids),
                        "snapshot_sha256": snapshot_sha,
                        "query": t_obj["user_query"],
                        "history_units": units,
                    }
                )
                gold_cases[case_id] = {
                    "case_id": case_id,
                    "legacy_case_id": legacy_case_id,
                    "user_id": uid,
                    "query": t_obj["user_query"],
                    "implicit_needs": t_obj.get("implicit_needs", ""),
                    "requirement": t_obj.get("requirement", ""),
                }

    return visible_cases, gold_cases


def _pack_personamem_messages(msgs: list[dict[str, Any]]) -> list[str]:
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
    """Byte-level SHA-256 verification of an upstream PersonaMem-v2 row (e.g. #2368) against frozen digests."""
    if expected_hist_sha256 is None and row_idx == 2368 and hf_rev == HF_PERSONAMEM_REV:
        expected_hist_sha256 = FROZEN_PERSONAMEM_ROW2368_HIST_SHA256

    base = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{hf_rev}"

    def _default_fetch(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "du-dhg-audit/3.4"})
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
