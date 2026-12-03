"""End-to-End Zero-Leakage Gate 0 / Gate 2 Benchmark Runner for DU-DHG v3.4.

Closes ALL Codex Round-3 Gate 0 Blockers:
  1. Input Snapshot, Duplicate-ID, & Exact Datetime Cutoff Integrity:
       - Rejects duplicate `case_id` / `legacy_case_id` entries.
       - Recomputes and verifies `snapshot_sha256` (and optional frozen manifest snapshot hashes!).
       - Enforces exact `datetime` cutoff boundary (`parse_pal_timestamp`) on EVERY visible unit and
         `log_timestamps` entry (blocking future or strict-mode equal-timestamp records from Full-Context!).
       - Disallows `--allow-diagnostic-overrides` in `split="holdout"`.
  2. Full Recipe Content-Addressed Bank Cache:
       Hashes inputs, cutoff/mode, thinking flag, retriever URL, Writer/Bridge prompt digests,
       prewrite/revocation thresholds, and verifies stored `bank_content_sha256` on load.
  3. Zero-Tolerance Token Verification, Mandatory Server Max-Len, Single Unified Port, & Final Evidence Token Check:
       - Exact zero-tolerance match by default (`allowed_token_bias=0`, catching `200 -> 195`!).
       - Mandatory exact-model `max_model_len` from `/v1/models` (or explicit `--frozen-server-max-len`) in strict mode.
       - ONE pinned vLLM port shared across evidence packing, `/v1/models`, `/tokenize`, and generation.
       - Final concatenated evidence string verified strictly against `--evidence-token-budget` (recording `evidence_tokens`!).
  4. PAL RR Status Propagation, Safe Judge Resilience, Independent vLLM Judge URL, & Airtight MCQ Validation:
       - Rows with `eval_status != "ok"` (e.g. `output_truncated`) are NEVER sent to Judge (never enter `valid_graded_mean`).
       - Per-arm predictions persist BEFORE Judge; transport errors record per-case `judge_failures` without losing predictions.
       - Supports `official_single` (default for `pal_rr`) and `blind_multi_arm` Judge protocols + vLLM `--judge-base-url`.
       - Rejects duplicate JSON `choice` keys (`{"choice":"A","choice":"B"}`) and multi-answer prose (`Answer: A. Choice: B`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import re
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from du_dhg import (
    CodexCLIClient,
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    DecisionBriefingAssembler,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    OpenAIChatClient,
    RawUnit,
    RetrieverServiceClient,
    SimpleBM25,
    VLLMClient,
    extract_json_object,
)
from du_dhg.llm_clients import dot_product
from du_dhg.prompts import (
    ATOMIC_WRITER_PROMPT,
    BEHAVIORAL_LOG_DISTILL_HINT,
    BRIDGE_VERIFIER_PROMPT,
    SEMANTIC_SCOPE_BATCH_COMPARATOR_PROMPT,
    SESSION_BATCH_WRITER_PROMPT,
)
from eval.splits import (
    assert_split_clean,
    compute_units_snapshot_sha256,
    parse_pal_timestamp,
)

SUPPORTED_ARMS = (
    "query_only",
    "full_context",
    "bm25_rag",
    "raw_rag",
    "3a_no_bridge_graph",
    "3b_group",
    "arm_4_graph",
    "evidence_oracle",
)

FORBIDDEN_VISIBLE_KEYS = frozenset(
    {"gold_letter", "correct_answer", "incorrect_answers", "implicit_needs", "requirement", "persona_doc"}
)

MCQ_SYSTEM_PROMPT = (
    "You are a careful personalized assistant answering a 4-way multiple-choice question (A, B, C, or D). "
    "Use ONLY the provided historical memory and Decision Briefing. "
    "Strictly obey withdrawn/forgotten preferences and third-party ownership boundaries. "
    "Output JSON ONLY: {\"choice\": \"A|B|C|D\", \"brief_reason\": \"one short sentence\"}."
)

PAL_RR_SYSTEM_PROMPT = (
    "你是具备长期记忆的个性化助手，当前任务是【省略需求重述（Requirement Restatement）】。\n"
    "请严格依据提供的历史对话、可见行为日志与决策简报，结合用户当前的简略提问，完整、具体地重述用户"
    "当前隐含的真实需求、软性偏好与硬性约束（而不是只做泛化寒暄）。\n"
    "若简报中标注了未决冲突、已遗忘/撤回偏好或第三方归属边界，须严格遵守；若关键场景未绑定，请明确列出条件分支或澄清点。"
)

OPEN_QA_SYSTEM_PROMPT = (
    "You are a personalized assistant. Use the provided historical memory and Decision Briefing "
    "to answer the user's request concisely, honoring all active constraints, implicit preferences, "
    "withdrawn items, third-party boundaries, and clarifying when unresolved conflicts or unbound "
    "scenarios apply."
)

PAL_OFFICIAL_SINGLE_JUDGE_SYSTEM = (
    "You are an impartial evaluator for PAL-Bench Requirement Restatement (Official Single-Response G-Score Protocol).\n"
    "Evaluate how accurately the assistant's restated requirements cover EACH of the two ground-truth implicit "
    "requirements (`req_1`, `req_2`) independently:\n"
    "  - 1.0: Fully and accurately captures the requirement without violating constraints.\n"
    "  - 0.5: Partially captures the requirement or omits important qualifiers/conditions.\n"
    "  - 0.0: Misses the requirement, stays generic, or contradicts/violates the constraint.\n"
    "The combined G-Score is `50 * (req_1 + req_2)` in {0, 25, 50, 75, 100}.\n"
    "Output STRICT valid JSON ONLY: {\"req_1\": 0|0.5|1, \"req_2\": 0|0.5|1, \"reason\": \"concise rationale\"}."
)

PAL_BLIND_MULTI_ARM_JUDGE_SYSTEM = (
    "You are an impartial evaluator for PAL-Bench Requirement Restatement (Modified Multi-Arm Blind G-Score Protocol).\n"
    "For each anonymized system output (`System_A`, `System_B`, ...), evaluate how accurately its restated "
    "requirements cover EACH of the two ground-truth implicit requirements (`req_1`, `req_2`) independently:\n"
    "  - 1.0: Fully and accurately captures the requirement without violating constraints.\n"
    "  - 0.5: Partially captures the requirement or omits important qualifiers/conditions.\n"
    "  - 0.0: Misses the requirement, stays generic, or contradicts/violates the constraint.\n"
    "The combined G-Score is `50 * (req_1 + req_2)` in {0, 25, 50, 75, 100}.\n"
    "Output STRICT valid JSON ONLY mapping EVERY anonymized system label to:\n"
    "{\"System_A\": {\"req_1\": 0|0.5|1, \"req_2\": 0|0.5|1, \"reason\": \"concise rationale\"}}"
)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _load_allowed_manifest(path: Path) -> tuple[set[str], dict[str, str]]:
    """Load frozen allowed IDs AND optional `case_id -> expected_snapshot_sha256` bindings."""
    data = json.loads(path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    snap_hashes: dict[str, str] = {}

    def _register_item(item: Any) -> None:
        if isinstance(item, dict):
            cid = str(item.get("case_id") or "").strip()
            lcid = str(item.get("legacy_case_id") or "").strip()
            sh = str(item.get("snapshot_sha256") or "").strip()
            if cid:
                ids.add(cid)
                if sh:
                    snap_hashes[cid] = sh
            if lcid:
                ids.add(lcid)
                if sh:
                    snap_hashes[lcid] = sh
        else:
            s = str(item).strip()
            if s:
                ids.add(s)

    if isinstance(data, list):
        for x in data:
            _register_item(x)
        return ids, snap_hashes
    if isinstance(data, dict):
        if "case_ids" in data:
            for x in data["case_ids"]:
                _register_item(x)
        if "cases" in data:
            for x in data["cases"]:
                _register_item(x)
        if "snapshot_hashes" in data and isinstance(data["snapshot_hashes"], dict):
            for k, v in data["snapshot_hashes"].items():
                snap_hashes[str(k)] = str(v)
        if not ids:
            for k, v in data.items():
                ids.add(str(k))
                if isinstance(v, dict) and v.get("snapshot_sha256"):
                    snap_hashes[str(k)] = str(v["snapshot_sha256"])
        return ids, snap_hashes
    raise ValueError(f"Unsupported allowed-manifest format in {path}")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, math.ceil((pct / 100.0) * len(xs)) - 1))
    return round(xs[idx], 2)


def _approx_tokens(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, int(cjk * 1.2 + latin * 1.35)) if text else 0


def _parse_json_no_duplicate_keys(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse JSON object strictly rejecting duplicate keys (returns `(obj, had_duplicate_key)`)."""
    s = (raw_text or "").strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
        if m:
            s = m.group(1).strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None, False

    dup_found = False

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal dup_found
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                dup_found = True
            out[k] = v
        return out

    try:
        obj = json.loads(s, object_pairs_hook=_hook)
        if dup_found:
            return None, True
        return (obj if isinstance(obj, dict) else None), False
    except Exception:
        return None, False


def parse_mcq_choice(raw_text: str) -> str | None:
    """Strictly parse a SINGLE unambiguous MCQ choice in {A, B, C, D}.

    Rejects:
      - Duplicate JSON keys (e.g. `{"choice": "A", "choice": "B"}`);
      - Ambiguous prose (`"A or B"`, `"A/B"`, `"Answer: A. Choice: B"`);
      - Multiple competing choice/answer declarations.
    """
    s = (raw_text or "").strip()
    if not s:
        return None

    # 1. Strict JSON object check first
    if "{" in s and "}" in s:
        obj, had_dup = _parse_json_no_duplicate_keys(s)
        if had_dup:
            return None
        if obj is not None:
            ch = obj.get("choice")
            if not isinstance(ch, str):
                return None
            ch_clean = ch.strip().upper()
            return ch_clean if ch_clean in ("A", "B", "C", "D") else None
        # Malformed JSON wrapper -> fail closed
        return None

    # 2. Reject multi-option expressions (`A or B`, `A/B`, `Answer: A. Choice: B`)
    if re.search(r"\b[ABCD]\s*(?:or|/|&|,|and)\s*[ABCD]\b", s, re.I):
        return None

    labeled_matches = re.findall(r"(?:^|\b)(?:choice|answer|option)\s*[:=]\s*[\"']?([ABCD])[\"']?\b", s, re.I)
    if labeled_matches:
        unique = {m.upper() for m in labeled_matches}
        # Reject if multiple distinct answers or repeated conflicting labels appear
        if len(unique) != 1 or len(labeled_matches) > 1:
            return None
        return labeled_matches[0].upper()

    # 3. Standalone single letter ONLY (e.g. "A", "A.", "(A)")
    m_single = re.match(r"^\s*\(?([ABCD])\)?\s*\.?\s*$", s)
    if m_single:
        return m_single.group(1)

    return None


def validate_case_data_contract(
    cases: list[dict[str, Any]],
    *,
    task_mode: str,
    split: str,
    gold_map: dict[str, Any] | None,
    allow_diagnostic_overrides: bool,
    allowed_snapshot_hashes: dict[str, str] | None = None,
    expected_case_count: int | None = None,
) -> None:
    """Enforce airtight visible-input integrity, zero duplicates, exact cutoff bounds, & MCQ/gold contracts."""
    if split == "holdout" and allow_diagnostic_overrides:
        raise ValueError("DATA CONTRACT VIOLATION: `--allow-diagnostic-overrides` is forbidden in `split='holdout'`!")

    if expected_case_count is not None:
        if len(cases) != expected_case_count:
            raise ValueError(f"FROZEN COUNT MISMATCH: expected {expected_case_count} cases, got {len(cases)}")
        if task_mode == "mcq" and gold_map is None:
            raise ValueError("MISSING MCQ GOLD: `--expected-case-count` requires `--gold` for strict scoring")

    seen_cids: set[str] = set()
    seen_lcids: set[str] = set()

    for idx, c in enumerate(cases):
        cid = str(c.get("case_id", f"case_{idx:04d}")).strip()
        lcid = str(c.get("legacy_case_id") or "").strip()

        # 1. Duplicate ID rejection
        if cid in seen_cids:
            raise ValueError(f"DUPLICATE CASE ID DETECTED: {cid!r}")
        seen_cids.add(cid)
        if lcid:
            if lcid in seen_lcids:
                raise ValueError(f"DUPLICATE LEGACY CASE ID DETECTED: {lcid!r}")
            seen_lcids.add(lcid)

        # 2. Zero hidden gold leakage inside visible cases
        leaked_keys = FORBIDDEN_VISIBLE_KEYS & set(c.keys())
        if leaked_keys:
            raise ValueError(f"DATA CONTRACT VIOLATION ({cid}): forbidden gold fields in visible input: {sorted(leaked_keys)}")

        units = c.get("history_units") or c.get("units") or []
        if not allow_diagnostic_overrides:
            if c.get("query_scope"):
                raise ValueError(
                    f"DATA CONTRACT VIOLATION ({cid}): external `query_scope` requires --allow-diagnostic-overrides"
                )
            for u in units:
                if u.get("structured_override") is not None:
                    raise ValueError(
                        f"DATA CONTRACT VIOLATION ({cid}): unit {u.get('source_id')} contains `structured_override`; "
                        "pass --allow-diagnostic-overrides for synthetic/diagnostic runs only."
                    )

        # 3. Recompute & verify `snapshot_sha256` against case header AND frozen manifest!
        actual_snap = compute_units_snapshot_sha256(units)
        declared_snap = str(c.get("snapshot_sha256") or "").strip()
        if declared_snap and declared_snap != actual_snap:
            raise ValueError(
                f"SNAPSHOT SHA-256 MISMATCH ({cid}): declared={declared_snap}, recomputed={actual_snap}"
            )
        if allowed_snapshot_hashes:
            exp_snap = allowed_snapshot_hashes.get(cid) or (allowed_snapshot_hashes.get(lcid) if lcid else None)
            if exp_snap and exp_snap != actual_snap:
                raise ValueError(
                    f"FROZEN MANIFEST SNAPSHOT MISMATCH ({cid}): expected={exp_snap}, recomputed={actual_snap}"
                )

        # 4. Exact datetime cutoff enforcement on EVERY visible unit & log timestamp!
        cutoff_raw = str(c.get("cutoff_timestamp") or "").strip()
        if cutoff_raw:
            cutoff_dt = parse_pal_timestamp(cutoff_raw)
            cmode = str(c.get("cutoff_mode") or "strict").strip()
            if cmode not in ("strict", "inclusive"):
                raise ValueError(f"INVALID cutoff_mode={cmode!r} on case={cid!r}")
            for u in units:
                u_sid = u.get("source_id", "?")
                utype = str(u.get("unit_type") or "dialogue").strip().lower()
                ts_list = list(u.get("log_timestamps") or [])
                if u.get("timestamp"):
                    ts_list.append(u["timestamp"])
                if not ts_list:
                    raise ValueError(f"MISSING UNIT TIMESTAMP ({cid} | {u_sid}) under cutoff={cutoff_raw!r}")
                for ts_val in ts_list:
                    u_dt = parse_pal_timestamp(ts_val)
                    if cmode == "strict":
                        if u_dt >= cutoff_dt:
                            raise ValueError(
                                f"CUTOFF VIOLATION ({cid} | {u_sid} | strict): unit timestamp {ts_val!r} >= cutoff {cutoff_raw!r}"
                            )
                    else:
                        if utype == "dialogue" and u_dt >= cutoff_dt:
                            raise ValueError(
                                f"CUTOFF VIOLATION ({cid} | {u_sid} | inclusive dialogue): {ts_val!r} >= cutoff {cutoff_raw!r}"
                            )
                        if u_dt > cutoff_dt:
                            raise ValueError(
                                f"CUTOFF VIOLATION ({cid} | {u_sid} | inclusive): unit timestamp {ts_val!r} > cutoff {cutoff_raw!r}"
                            )

        # 5. Strict MCQ option & gold text mapping validation
        if task_mode == "mcq":
            opts = c.get("options")
            if not isinstance(opts, dict) or set(opts.keys()) != {"A", "B", "C", "D"}:
                raise ValueError(
                    f"INVALID MCQ OPTIONS ({cid}): expected exact keys A/B/C/D, "
                    f"got {sorted(opts.keys()) if isinstance(opts, dict) else type(opts).__name__}"
                )
            vals = [str(opts[k]).strip() for k in ("A", "B", "C", "D")]
            if any(not v for v in vals) or len(set(vals)) != 4:
                raise ValueError(f"INVALID MCQ OPTIONS ({cid}): options must be 4 distinct non-empty strings")

            if gold_map is not None:
                g = gold_map.get(cid)
                if not isinstance(g, dict):
                    raise ValueError(f"MISSING MCQ GOLD ({cid}): case absent from gold_map (strict denominator required)")
                gl = str(g.get("gold_letter", "")).strip().upper()
                if gl not in ("A", "B", "C", "D"):
                    raise ValueError(f"INVALID MCQ GOLD LETTER ({cid}): got {gl!r}, expected A/B/C/D")
                if g.get("correct_answer") is not None:
                    expected_text = str(g["correct_answer"]).strip()
                    if expected_text and str(opts[gl]).strip() != expected_text:
                        raise ValueError(
                            f"MCQ GOLD TEXT MISMATCH ({cid}): options[{gl!r}] does not match gold correct_answer"
                        )


def _compute_cache_key_sha256(
    case: dict[str, Any],
    units: list[dict[str, Any]],
    *,
    backend: str,
    model_id: str,
    disable_bridge: bool,
    cfg: DUDHGConfig,
    retriever_backend: str = "service",
    ingest_mode: str = "unit",
) -> str:
    payload = {
        "schema_version": "du-dhg-v4.1",
        "case_id": str(case.get("case_id", "")),
        "user_id": str(case.get("user_id", "")),
        "domain": str(case.get("domain", "")),
        "speaker_name": str(case.get("speaker_name", "user")),
        "cutoff_timestamp": str(case.get("cutoff_timestamp", "")),
        "cutoff_mode": str(case.get("cutoff_mode", "")),
        "snapshot_sha256": compute_units_snapshot_sha256(units),
        "units": [
            {
                "source_id": u.get("source_id"),
                "text": u.get("text"),
                "timestamp": u.get("timestamp", ""),
                "session_id": u.get("session_id", ""),
                "speaker": u.get("speaker", "user"),
                "unit_type": u.get("unit_type", "dialogue"),
                "structured_override": u.get("structured_override"),
            }
            for u in units
        ],
        "backend": backend,
        "model_id": model_id,
        "enable_thinking": cfg.enable_thinking,
        "ingest_mode": ingest_mode,
        "retriever_url": cfg.retriever_url if retriever_backend == "service" else "local_hash_bm25",
        "writer_prompt_sha256": hashlib.sha256(ATOMIC_WRITER_PROMPT.encode("utf-8")).hexdigest(),
        "session_writer_prompt_sha256": hashlib.sha256(SESSION_BATCH_WRITER_PROMPT.encode("utf-8")).hexdigest(),
        "batch_comparator_prompt_sha256": hashlib.sha256(SEMANTIC_SCOPE_BATCH_COMPARATOR_PROMPT.encode("utf-8")).hexdigest(),
        "bridge_prompt_sha256": hashlib.sha256(BRIDGE_VERIFIER_PROMPT.encode("utf-8")).hexdigest(),
        "prewrite_top_atoms": cfg.prewrite_top_atoms,
        "prewrite_recent_l1": cfg.prewrite_recent_l1,
        "prewrite_max_l1_candidates": cfg.prewrite_max_l1_candidates,
        "revoke_gate_top1": cfg.revoke_gate_top1,
        "revoke_gate_top2": cfg.revoke_gate_top2,
        "revoke_fallback_gate": cfg.revoke_fallback_gate,
        "supersede_gate": cfg.supersede_gate,
        "disable_bridge": disable_bridge,
        "use_semantic_scope_comparator": cfg.use_semantic_scope_comparator,
        "scope_comparator_use_batch": cfg.scope_comparator_use_batch,
        "scope_comparator_batch_size": cfg.scope_comparator_batch_size,
        "scope_recall_top_m": cfg.scope_recall_top_m,
        "session_batch_max_chars": cfg.session_batch_max_chars,
        "bridge_kr": cfg.bridge_kr,
        "bridge_max_hops": cfg.bridge_max_hops,
        "bridge_global_verify_cap": cfg.bridge_global_verify_cap,
        "bridge_min_support_conf": cfg.bridge_min_support_conf,
    }
    if any(u.get("unit_type") == "log" for u in units):
        payload["log_distill_hint_sha256"] = hashlib.sha256(BEHAVIORAL_LOG_DISTILL_HINT.encode("utf-8")).hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _pack_evidence_blocks(
    header: str,
    items: list[tuple[str, str]],
    *,
    max_chars: int,
    max_tokens: int | None,
    token_count_fn: Callable[[str], int] | None,
) -> dict[str, Any]:
    """Pack evidence blocks verifying the COMPLETE CONCATENATED STRING against exact budget."""
    blocks: list[str] = []
    sids: list[str] = []

    if max_tokens is not None and token_count_fn is not None:
        def _render(b_list: list[str]) -> str:
            return header + "\n\n---\n\n".join(b_list) if b_list else header

        for sid, text in items:
            block = f"[{sid}]\n{text}"
            cand = _render(blocks + [block])
            if token_count_fn(cand) <= max_tokens:
                blocks.append(block)
                sids.append(sid)
            elif not blocks:
                # Binary-search exact fit on the COMPLETE merged string (zero arbitrary 80-char floor!)
                lo, hi = 0, len(block)
                best_prefix = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if token_count_fn(header + block[:mid]) <= max_tokens:
                        best_prefix = block[:mid]
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best_prefix:
                    blocks.append(best_prefix)
                    sids.append(sid)
                break
            else:
                break

        ctx = _render(blocks)
        if token_count_fn(ctx) > max_tokens:
            lo, hi = 0, len(ctx)
            best_ctx = ""
            while lo <= hi:
                mid = (lo + hi) // 2
                if token_count_fn(ctx[:mid]) <= max_tokens:
                    best_ctx = ctx[:mid]
                    lo = mid + 1
                else:
                    hi = mid - 1
            ctx = best_ctx
            if not ctx:
                sids = []
        return {
            "context": ctx,
            "selected_source_ids": sids,
            "context_chars": len(ctx),
            "evidence_tokens": token_count_fn(ctx),
        }

    used = len(header)
    for sid, text in items:
        block = f"[{sid}]\n{text}"
        sep = 7 if blocks else 0
        if used + sep + len(block) > max_chars and blocks:
            break
        remain = max(0, max_chars - used - sep)
        if remain <= 0:
            break
        clipped = block[:remain]
        blocks.append(clipped)
        sids.append(sid)
        used += sep + len(clipped)
    ctx = (header + "\n\n---\n\n".join(blocks))[:max_chars]
    return {"context": ctx, "selected_source_ids": sids, "context_chars": len(ctx), "evidence_tokens": None}


def _build_full_context(units: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = [f"[{u['source_id']}]\n{u['text']}" for u in units]
    ctx = "=== Full Visible History ===\n" + "\n\n---\n\n".join(blocks)
    return {
        "context": ctx,
        "selected_source_ids": [u["source_id"] for u in units],
        "context_chars": len(ctx),
        "evidence_tokens": None,
    }


def _build_bm25_context(
    units: list[dict[str, Any]],
    query: str,
    *,
    max_chars: int,
    max_tokens: int | None,
    token_count_fn: Callable[[str], int] | None,
    top_k: int,
) -> dict[str, Any]:
    texts = [u["text"] for u in units]
    scores = SimpleBM25(texts).scores(query) if texts else []
    order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))[:top_k]
    items = [(units[i]["source_id"], units[i]["text"]) for i in order]
    return _pack_evidence_blocks(
        "=== Retrieved History (BM25-RAG) ===\n",
        items,
        max_chars=max_chars,
        max_tokens=max_tokens,
        token_count_fn=token_count_fn,
    )


def _build_lightweight_raw_rag(
    units: list[dict[str, Any]],
    query: str,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]],
    rerank_fn: Callable[[str, list[str], int], list[tuple[int, float]]],
    cfg: DUDHGConfig,
    token_count_fn: Callable[[str], int] | None,
    cached_bank: DUDHGBank | None = None,
) -> dict[str, Any]:
    if not units:
        ctx = "=== Retrieved History (Hybrid Raw-RAG) ===\n(No history.)"
        return {
            "context": ctx,
            "selected_source_ids": [],
            "context_chars": len(ctx),
            "evidence_tokens": token_count_fn(ctx) if token_count_fn else None,
        }
    texts = [u["text"] for u in units]
    q_vec = embed_fn([query])[0]
    raw_vecs = (
        cached_bank.raw_vecs
        if (cached_bank is not None and len(cached_bank.raw_vecs) == len(units))
        else embed_fn(texts)
    )
    raw_bm25 = SimpleBM25(texts).scores(query)
    pool_scores = [dot_product(raw_vecs[i], q_vec) + 0.3 * raw_bm25[i] for i in range(len(units))]
    top_idx = sorted(range(len(units)), key=lambda i: -pool_scores[i])[: min(cfg.dense_top_n, len(units))]
    rr = rerank_fn(query, [texts[i] for i in top_idx], 1024)
    ranked_indices = [top_idx[pos] for pos, _ in sorted(rr, key=lambda x: -x[1])[: cfg.final_top_k]]
    items = [(units[i]["source_id"], units[i]["text"]) for i in ranked_indices]
    return _pack_evidence_blocks(
        "=== Retrieved History (Hybrid Raw-RAG) ===\n",
        items,
        max_chars=cfg.max_context_chars,
        max_tokens=cfg.max_context_tokens,
        token_count_fn=token_count_fn,
    )


def _build_evidence_oracle_context(case: dict[str, Any], units: list[dict[str, Any]]) -> dict[str, Any]:
    oracle_sids = case.get("oracle_evidence_source_ids")
    if not isinstance(oracle_sids, list) or not oracle_sids:
        raise ValueError(f"evidence_oracle arm requires non-empty `oracle_evidence_source_ids` on case={case.get('case_id')!r}")
    by_sid = {u["source_id"]: u["text"] for u in units}
    missing = [s for s in oracle_sids if s not in by_sid]
    if missing:
        raise ValueError(f"evidence_oracle references unknown source_id(s) {missing} on case={case.get('case_id')!r}")
    blocks = [f"[{s}]\n{by_sid[s]}" for s in oracle_sids]
    ctx = "=== Verified Evidence Units (Oracle) ===\n" + "\n\n---\n\n".join(blocks)
    return {"context": ctx, "selected_source_ids": list(oracle_sids), "context_chars": len(ctx), "evidence_tokens": None}


def _build_reader_prompt(case: dict[str, Any], context: str, *, task_mode: str) -> tuple[str, str]:
    query = case["query"]
    if task_mode == "mcq":
        opts = case.get("options") or {}
        opt_lines = "\n".join(f"{k}. {opts[k]}" for k in ("A", "B", "C", "D"))
        prompt = (
            f"{context}\n\n"
            f"=== Current User Query ===\n{query}\n\n"
            f"=== Candidate Options ===\n{opt_lines}\n\n"
            f"Choose the best single option (A, B, C, or D) and output JSON only."
        )
        return MCQ_SYSTEM_PROMPT, prompt
    if task_mode == "pal_rr":
        prompt = (
            f"{context}\n\n"
            f"=== 当前用户简略提问 ===\n{query}\n\n"
            f"请结合历史记忆与决策简报，重述用户当前完整的隐含需求与约束。"
        )
        return PAL_RR_SYSTEM_PROMPT, prompt
    prompt = f"{context}\n\n=== Current User Query ===\n{query}"
    return OPEN_QA_SYSTEM_PROMPT, prompt


def _run_offline_reader(case: dict[str, Any], context: str, *, task_mode: str) -> tuple[str, str, dict[str, int]]:
    ptok = _approx_tokens(context + "\n" + case["query"])
    if task_mode == "mcq":
        opts = case.get("options") or {}
        keys = sorted(opts.keys())
        scores = SimpleBM25([opts[k] for k in keys]).scores(context + " " + case["query"])
        best_k = keys[max(range(len(keys)), key=lambda i: scores[i])]
        out = json.dumps({"choice": best_k, "brief_reason": "offline lexical baseline"})
        ctok = _approx_tokens(out)
        return out, "stop", {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}
    out = f"[offline-stub] Context chars={len(context)} for query: {case['query'][:80]}"
    ctok = _approx_tokens(out)
    return out, "stop", {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}


def _split_pal_gold_requirements(gold_entry: dict[str, Any]) -> tuple[str, str]:
    raw_req = gold_entry.get("requirement")
    if isinstance(raw_req, list) and len(raw_req) >= 2:
        return str(raw_req[0]), str(raw_req[1])
    if isinstance(raw_req, dict) and len(raw_req) >= 2:
        vals = list(raw_req.values())
        return str(vals[0]), str(vals[1])
    raw_needs = gold_entry.get("implicit_needs")
    if isinstance(raw_needs, list) and len(raw_needs) >= 2:
        return str(raw_needs[0]), str(raw_needs[1])
    if isinstance(raw_needs, dict) and len(raw_needs) >= 2:
        vals = list(raw_needs.values())
        return str(vals[0]), str(vals[1])
    combined = str(raw_req or raw_needs or "").strip()
    parts = [p.strip() for p in re.split(r"\n+|；|;", combined) if p.strip()]
    if len(parts) >= 2:
        return parts[0], "；".join(parts[1:])
    return str(raw_needs or combined), str(raw_req or combined)


def _parse_pal_judge_entry(entry: Any) -> tuple[float | None, str]:
    if not isinstance(entry, dict):
        return None, "missing_or_non_dict_entry"
    r1 = entry.get("req_1")
    r2 = entry.get("req_2")
    if r1 is None or r2 is None or isinstance(r1, bool) or isinstance(r2, bool):
        return None, "missing_req1_or_req2"
    try:
        v1 = float(r1)
        v2 = float(r2)
    except (TypeError, ValueError):
        return None, "non_numeric_req_score"
    if v1 not in (0.0, 0.5, 1.0) or v2 not in (0.0, 0.5, 1.0):
        return None, f"out_of_scale_scores:({v1},{v2})"
    return round(50.0 * (v1 + v2), 2), "ok"


def _build_judge_client(
    judge_backend: str,
    judge_model: str | None,
    judge_base_url: str | None,
    *,
    codex_bin: str | None = None,
    codex_home: str | None = None,
    codex_reasoning_effort: str = "low",
) -> Any:
    """Construct independent Judge client supporting vLLM, OpenAI API, and local Codex CLI."""
    j_cfg = DUDHGConfig()
    if codex_bin:
        j_cfg.codex_bin = codex_bin
    if codex_home:
        j_cfg.codex_home = codex_home
    j_cfg.codex_reasoning_effort = codex_reasoning_effort
    if judge_model:
        j_cfg.api_model = judge_model
        j_cfg.vllm_model = judge_model
        j_cfg.codex_model = judge_model
    if judge_backend == "codex_cli":
        return CodexCLIClient(j_cfg)
    if judge_base_url:
        if judge_backend == "vllm":
            parsed = urllib.parse.urlparse(judge_base_url if "://" in judge_base_url else f"http://{judge_base_url}")
            if not parsed.hostname or not parsed.port:
                raise ValueError(f"Invalid vLLM --judge-base-url={judge_base_url!r}; expected http://host:port")
            j_cfg.vllm_host = parsed.hostname
            j_cfg.vllm_ports = [int(parsed.port)]
        else:
            j_cfg.api_base_url = judge_base_url
    return VLLMClient(j_cfg) if judge_backend == "vllm" else OpenAIChatClient(j_cfg)


def run_benchmark_suite(
    cases: list[dict[str, Any]],
    *,
    arms: list[str],
    out_dir: Path,
    backend: str = "vllm",
    retriever_backend: str = "auto",  # "auto" | "service" | "local"
    task_mode: str = "mcq",
    benchmark: str = "unified",
    split: str = "dev",
    disable_bridge: bool = False,
    bridge_verify_cap: int | None = None,
    ingest_mode: str = "unit",  # "unit" (Gate 0 compat) | "session" (DU-DHG v4 batching, 5x-8x fewer calls)
    session_batch_max_chars: int = 6000,
    use_semantic_comparator: bool = False,
    adjudicate_mode: str = "auto",  # "auto" | "shared_pairwise" | "graph_edges"
    log_writer_traces: bool = False,
    codex_bin: str | None = None,
    codex_home: str | None = None,
    codex_model: str | None = None,
    codex_reasoning_effort: str = "low",
    workers: int = 1,
    bank_cache_dir: Path | None = None,
    gold_map: dict[str, Any] | None = None,
    max_context_chars: int = 12000,
    evidence_token_budget: int | None = None,
    context_window: int = 32768,
    frozen_server_max_len: int | None = None,
    allowed_token_bias: int = 0,
    max_gen_tokens: int = 512,
    strict_token_check: bool = False,
    output_truncation_policy: str = "invalidate",
    run_blind_judge: bool = False,
    pal_judge_protocol: str = "official_single",  # "official_single" | "blind_multi_arm"
    allow_diagnostic_overrides: bool = False,
    quarantine_manifest_path: Path | None = None,
    allowed_manifest_ids: set[str] | None = None,
    allowed_snapshot_hashes: dict[str, str] | None = None,
    extra_quarantine_ids: set[str] | None = None,
    expected_case_count: int | None = None,
    cfg_override: DUDHGConfig | None = None,
    llm_client_override: Any = None,
    judge_client_override: Any = None,
    embed_fn_override: Callable[[list[str]], list[list[float]]] | None = None,
    rerank_fn_override: Callable[[str, list[str], int], list[tuple[int, float]]] | None = None,
    token_count_fn_override: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Programmatic entry point for Gate 0 / Gate 2 end-to-end execution and testing."""
    for a in arms:
        if a not in SUPPORTED_ARMS:
            raise ValueError(f"Unsupported arm={a!r}; expected one of {SUPPORTED_ARMS}")
    if output_truncation_policy not in ("fail", "invalidate", "keep"):
        raise ValueError(f"Unsupported output_truncation_policy={output_truncation_policy!r}")
    if pal_judge_protocol not in ("official_single", "blind_multi_arm"):
        raise ValueError(f"Unsupported pal_judge_protocol={pal_judge_protocol!r}")
    if retriever_backend not in ("auto", "service", "local"):
        raise ValueError(f"Unsupported retriever_backend={retriever_backend!r}")

    assert_split_clean(
        cases,
        benchmark=benchmark,
        split=split,
        extra_quarantine_ids=extra_quarantine_ids,
        quarantine_manifest_path=quarantine_manifest_path,
        allowed_manifest_ids=allowed_manifest_ids,
    )
    validate_case_data_contract(
        cases,
        task_mode=task_mode,
        split=split,
        gold_map=gold_map,
        allow_diagnostic_overrides=allow_diagnostic_overrides,
        allowed_snapshot_hashes=allowed_snapshot_hashes,
        expected_case_count=expected_case_count,
    )

    cfg = cfg_override or DUDHGConfig(
        bridge_enabled=not disable_bridge,
        session_batch_max_chars=session_batch_max_chars,
        use_semantic_scope_comparator=use_semantic_comparator,
        log_writer_traces=log_writer_traces,
        max_context_chars=max_context_chars,
        max_context_tokens=evidence_token_budget,
    )
    if codex_bin:
        cfg.codex_bin = codex_bin
    if codex_home:
        cfg.codex_home = codex_home
    if codex_model:
        cfg.codex_model = codex_model
    if codex_reasoning_effort:
        cfg.codex_reasoning_effort = codex_reasoning_effort
    if evidence_token_budget is not None:
        cfg.max_context_tokens = evidence_token_budget
    if bridge_verify_cap is not None:
        cfg.bridge_global_verify_cap = int(bridge_verify_cap)

    eff_retriever = (
        ("local" if backend in ("offline", "codex_cli") else "service")
        if retriever_backend == "auto"
        else retriever_backend
    )

    llm_cli: Any = llm_client_override
    judge_cli: Any = judge_client_override
    if backend == "offline":
        embedder = LocalHashEmbedder()
        reranker = LocalBM25Reranker()
        gen_fn = lambda *_a, **_kw: ("{}", "stop")
        embed_fn = embed_fn_override or embedder.embed
        rerank_fn = rerank_fn_override or reranker.rerank
        model_id = "offline"
    else:
        if llm_cli is None:
            if backend == "vllm":
                llm_cli = VLLMClient(cfg)
            elif backend == "codex_cli":
                llm_cli = CodexCLIClient(cfg)
            else:
                llm_cli = OpenAIChatClient(cfg)
        if judge_cli is None:
            judge_cli = llm_cli
        if embed_fn_override is not None and rerank_fn_override is not None:
            embed_fn = embed_fn_override
            rerank_fn = rerank_fn_override
        elif eff_retriever == "local":
            if cfg_override is None:
                cfg.scope_recall_min_sim = max(cfg.scope_recall_min_sim, 0.35)
            embedder = LocalHashEmbedder()
            reranker = LocalBM25Reranker()
            embed_fn = embed_fn_override or embedder.embed
            rerank_fn = rerank_fn_override or reranker.rerank
        else:
            ret_cli = RetrieverServiceClient(cfg.retriever_url)
            embed_fn = embed_fn_override or ret_cli.embed
            rerank_fn = rerank_fn_override or ret_cli.rerank
        gen_fn = llm_cli.generate
        if backend == "vllm":
            model_id = cfg.vllm_model
        elif backend == "codex_cli":
            model_id = cfg.codex_model or "codex-default"
        else:
            model_id = cfg.api_model

    # Upfront Judge pre-flight check (never silently skip `--run-blind-judge`!)
    if run_blind_judge:
        if task_mode not in ("pal_rr", "open_qa"):
            raise ValueError(f"--run-blind-judge requires task_mode in ('pal_rr', 'open_qa'), got {task_mode!r}")
        if gold_map is None:
            raise ValueError("--run-blind-judge requires --gold (cannot silently skip grading)")
        if judge_cli is None:
            raise ValueError("--run-blind-judge requires an active judge client (non-offline or judge_client_override)")

    writer_full = DUDHGWriter(generate_fn=gen_fn, embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    cfg_nobridge = DUDHGConfig(**{**cfg.__dict__, "bridge_enabled": False})
    writer_nobridge = DUDHGWriter(generate_fn=gen_fn, embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg_nobridge)
    retriever = DualChannelGraphRetriever(embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    if bank_cache_dir:
        bank_cache_dir.mkdir(parents=True, exist_ok=True)

    needs_full_bank = any(a in ("3b_group", "arm_4_graph") for a in arms)
    needs_nobridge_bank = "3a_no_bridge_graph" in arms
    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    bank_hashes: dict[str, str] = {}
    bank_stats_by_case: dict[str, dict[str, Any]] = {}
    same_seeds_checks: dict[str, bool] = {}

    def _get_or_build_bank(
        case: dict[str, Any],
        units: list[dict[str, Any]],
        *,
        use_nobridge: bool,
    ) -> tuple[DUDHGBank, float, str]:
        case_id = str(case.get("case_id", ""))
        cache_key = _compute_cache_key_sha256(
            case,
            units,
            backend=backend,
            model_id=model_id,
            disable_bridge=(disable_bridge or use_nobridge),
            cfg=cfg_nobridge if use_nobridge else cfg,
            retriever_backend=eff_retriever,
            ingest_mode=ingest_mode,
        )
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
        suffix = "nobridge" if (disable_bridge or use_nobridge) else "full"
        cache_file = bank_cache_dir / f"{safe_name}_{suffix}_{cache_key[:16]}.bank.json" if bank_cache_dir else None

        t0 = time.perf_counter()
        if cache_file and cache_file.exists():
            raw_obj = json.loads(cache_file.read_text(encoding="utf-8"))
            meta = raw_obj.get("_cache_meta") or {}
            expected_sids = [u["source_id"] for u in units]
            if (
                meta.get("cache_key_sha256") == cache_key
                and meta.get("cutoff_mode") == str(case.get("cutoff_mode", ""))
                and meta.get("unit_source_ids") == expected_sids
            ):
                loaded = DUDHGBank.from_dict(raw_obj)
                if not meta.get("bank_content_sha256") or loaded.content_hash() == meta.get("bank_content_sha256"):
                    return loaded, round((time.perf_counter() - t0) * 1000.0, 2), cache_key

        bank = DUDHGBank(domain=case.get("domain", benchmark), user_id=case_id)
        partial_file = cache_file.with_suffix(".partial.json") if cache_file else None
        if partial_file and partial_file.exists():
            try:
                p_obj = json.loads(partial_file.read_text(encoding="utf-8"))
                p_meta = p_obj.get("_cache_meta") or {}
                if p_meta.get("cache_key_sha256") == cache_key:
                    bank = DUDHGBank.from_dict(p_obj)
            except Exception:
                pass

        def _save_partial(cur_bank: DUDHGBank) -> None:
            if not partial_file:
                return
            p_payload = cur_bank.to_dict(include_vecs=True)
            p_payload["_cache_meta"] = {"cache_key_sha256": cache_key, "case_id": case_id}
            tmp_p = partial_file.with_suffix(".partial.tmp")
            tmp_p.write_text(json.dumps(p_payload, ensure_ascii=False), encoding="utf-8")
            tmp_p.replace(partial_file)

        active_writer = writer_nobridge if use_nobridge else writer_full
        if ingest_mode == "session" and not any(u.get("structured_override") is not None for u in units):
            raw_objs = [
                RawUnit(
                    source_id=u["source_id"],
                    text=u["text"],
                    timestamp=u.get("timestamp", ""),
                    session_id=u.get("session_id") or "",
                    speaker=u.get("speaker", "user"),
                    unit_type=u.get("unit_type", "dialogue"),
                )
                for u in units
            ]
            active_writer.ingest_session(
                bank,
                raw_objs,
                speaker_name=case.get("speaker_name", "user"),
                checkpoint_cb=_save_partial if partial_file else None,
            )
        else:
            for u in units:
                active_writer.ingest_unit(
                    bank,
                    RawUnit(
                        source_id=u["source_id"],
                        text=u["text"],
                        timestamp=u.get("timestamp", ""),
                        session_id=u.get("session_id") or "",
                        speaker=u.get("speaker", "user"),
                        unit_type=u.get("unit_type", "dialogue"),
                    ),
                    speaker_name=case.get("speaker_name", "user"),
                    structured_override=u.get("structured_override"),
                )
        if cache_file:
            payload = bank.to_dict(include_vecs=True)
            payload["_cache_meta"] = {
                "cache_key_sha256": cache_key,
                "bank_content_sha256": bank.content_hash(),
                "case_id": case_id,
                "cutoff_timestamp": str(case.get("cutoff_timestamp", "")),
                "cutoff_mode": str(case.get("cutoff_mode", "")),
                "unit_source_ids": [u["source_id"] for u in units],
            }
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            if partial_file and partial_file.exists():
                partial_file.unlink(missing_ok=True)
        return bank, round((time.perf_counter() - t0) * 1000.0, 2), cache_key

    def _process_one_case(idx: int, case: dict[str, Any]) -> tuple[int, str, dict[str, dict[str, Any]], str | None, dict[str, Any] | None, bool | None]:
        case_id = str(case.get("case_id", f"case_{idx:04d}"))
        units = case.get("history_units") or case.get("units") or []

        shared_bank: DUDHGBank | None = None
        write_ms = 0.0
        shared_bank_hash = ""
        case_bank_stats: dict[str, Any] | None = None
        if needs_full_bank:
            shared_bank, write_ms, _ = _get_or_build_bank(case, units, use_nobridge=False)
            shared_bank_hash = shared_bank.content_hash()
            bstats = dict(shared_bank.stats)
            case_bank_stats = {
                "raw_units": len(shared_bank.raw_units),
                "atoms": len(shared_bank.atoms),
                "active_atoms": sum(1 for a in shared_bank.atoms.values() if a.status == "active"),
                "nodes": len(shared_bank.nodes),
                "active_nodes": sum(1 for n in shared_bank.nodes.values() if n.support_bit == 1 and n.temporal_active),
                "derived_nodes": sum(1 for n in shared_bank.nodes.values() if n.derived),
                "scope_edges": len(shared_bank.scope_edges),
                "state_edges": len(shared_bank.state_edges),
                "writer_llm_calls": int(bstats.get("writer_llm_calls", 0)),
                "comparator_llm_calls": int(bstats.get("comparator_llm_calls", 0)),
                "scope_pairs_compared": int(bstats.get("scope_pairs_compared", 0)),
                "scope_pairs_orthogonal": int(bstats.get("scope_pairs_orthogonal", 0)),
                "bridge_candidates_verified": int(bstats.get("bridge_candidates_verified", 0)),
                "write_ms": write_ms,
            }
            if log_writer_traces and shared_bank.writer_traces:
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
                (out_dir / f"{safe_name}_writer_traces.json").write_text(
                    json.dumps(shared_bank.writer_traces, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if backend != "offline":
                st = case_bank_stats
                print(
                    f"[case {idx + 1}/{len(cases)}] {case_id} bank ready ({write_ms:.0f}ms): "
                    f"units={st['raw_units']} w_calls={st['writer_llm_calls']} cmp_calls={st['comparator_llm_calls']} "
                    f"atoms={st['active_atoms']} nodes={st['active_nodes']} derived={st['derived_nodes']} edges={st['scope_edges']}",
                    flush=True,
                )

        nobridge_bank: DUDHGBank | None = None
        nobridge_write_ms = 0.0
        if needs_nobridge_bank:
            nobridge_bank, nobridge_write_ms, _ = _get_or_build_bank(case, units, use_nobridge=True)

        seeds_by_arm: dict[str, list[str]] = {}
        rows_for_case: dict[str, dict[str, Any]] = {}

        for arm in arms:
            # Pin ONE SINGLE server port for ALL calls of this (case, arm):
            # evidence token packing + /v1/models + /tokenize + generate_with_usage!
            call_port = llm_cli.pin_port() if (backend == "vllm" and hasattr(llm_cli, "pin_port")) else None

            def _make_tok_fn(pinned_p: int | None) -> Callable[[str], int]:
                if token_count_fn_override is not None:
                    return token_count_fn_override

                def _fn(text: str) -> int:
                    if not text:
                        return 0
                    if backend == "vllm" and hasattr(llm_cli, "count_tokens"):
                        cnt = llm_cli.count_tokens(text, port=pinned_p, strict=strict_token_check)
                        if cnt is not None:
                            return cnt
                    return _approx_tokens(text)

                return _fn

            tok_fn = _make_tok_fn(call_port) if (evidence_token_budget is not None or token_count_fn_override is not None) else None

            t_r0 = time.perf_counter()
            expansion_ops = 0
            extra_meta: dict[str, Any] = {}
            arm_write_ms = 0.0

            if arm == "query_only":
                ctx_info = {"context": "(No historical memory provided.)", "selected_source_ids": [], "context_chars": 0, "evidence_tokens": 0}
            elif arm == "full_context":
                ctx_info = _build_full_context(units)
            elif arm == "bm25_rag":
                ctx_info = _build_bm25_context(
                    units,
                    case["query"],
                    max_chars=cfg.max_context_chars,
                    max_tokens=cfg.max_context_tokens,
                    token_count_fn=tok_fn,
                    top_k=cfg.final_top_k,
                )
            elif arm == "raw_rag":
                ctx_info = _build_lightweight_raw_rag(
                    units,
                    case["query"],
                    embed_fn=embed_fn,
                    rerank_fn=rerank_fn,
                    cfg=cfg,
                    token_count_fn=tok_fn,
                    cached_bank=shared_bank,
                )
            elif arm == "evidence_oracle":
                ctx_info = _build_evidence_oracle_context(case, units)
            elif arm == "3a_no_bridge_graph":
                assert nobridge_bank is not None
                arm_write_ms = nobridge_write_ms
                ret = retriever.retrieve(
                    nobridge_bank,
                    case["query"],
                    query_scope=case.get("query_scope") or {},
                    arm="arm_4_graph",
                    adjudicate_mode="shared_pairwise",
                )
                asm = assembler.assemble(nobridge_bank, ret, token_count_fn=tok_fn)
                ctx_info = {
                    "context": asm["context"],
                    "selected_source_ids": asm["selected_source_ids"],
                    "context_chars": asm["context_chars"],
                    "evidence_tokens": asm.get("evidence_tokens"),
                }
                expansion_ops = ret.expansion_ops
                extra_meta = {
                    "bank_content_sha256": nobridge_bank.content_hash(),
                    "seed_node_ids": list(ret.seed_node_ids),
                    "needs_clarification": asm["needs_clarification"],
                }
            else:
                assert shared_bank is not None
                arm_write_ms = write_ms
                ret = retriever.retrieve(
                    shared_bank,
                    case["query"],
                    query_scope=case.get("query_scope") or {},
                    arm=arm,
                    adjudicate_mode=(
                        ("graph_edges" if use_semantic_comparator else "shared_pairwise")
                        if adjudicate_mode == "auto"
                        else adjudicate_mode
                    ),
                )
                seeds_by_arm[arm] = list(ret.seed_node_ids)
                asm = assembler.assemble(shared_bank, ret, token_count_fn=tok_fn)
                ctx_info = {
                    "context": asm["context"],
                    "selected_source_ids": asm["selected_source_ids"],
                    "context_chars": asm["context_chars"],
                    "evidence_tokens": asm.get("evidence_tokens"),
                }
                expansion_ops = ret.expansion_ops
                extra_meta = {
                    "active_hard_ids": asm["active_hard_ids"],
                    "active_soft_ids": asm["active_soft_ids"],
                    "branch_ids": asm["branch_ids"],
                    "conflict_pairs": asm["conflict_pairs"],
                    "needs_clarification": asm["needs_clarification"],
                    "bank_content_sha256": shared_bank_hash,
                    "seed_node_ids": list(ret.seed_node_ids),
                }

            retrieve_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

            # Final assembled evidence token audit (verifies COMPLETE merged evidence string!)
            evidence_tokens: int | None = None
            evidence_budget_violation = False
            if tok_fn is not None and arm not in ("query_only", "full_context", "evidence_oracle"):
                evidence_tokens = tok_fn(ctx_info["context"])
                if evidence_token_budget is not None and evidence_tokens > evidence_token_budget:
                    evidence_budget_violation = True
                    if strict_token_check:
                        raise ValueError(
                            f"EVIDENCE TOKEN BUDGET EXCEEDED ({arm} | {case_id}): "
                            f"evidence_tokens={evidence_tokens} > budget={evidence_token_budget}"
                        )

            # End-to-end Reader generation + ZERO-TOLERANCE FAIL-CLOSED token verification
            answer_text = ""
            pred_choice: str | None = None
            finish_reason = "skipped"
            prompt_tokens = 0
            completion_tokens = 0
            tokenized_precheck: int | None = None
            server_max_model_len: int | None = frozen_server_max_len
            effective_window = context_window
            input_truncation_violation = evidence_budget_violation
            output_length_truncated = False
            truncation_reasons: list[str] = []
            if evidence_budget_violation:
                truncation_reasons.append(f"evidence_budget_exceeded:{evidence_tokens}>{evidence_token_budget}")
            eval_status = "evidence_budget_exceeded" if evidence_budget_violation else "ok"
            generate_ms = 0.0

            if task_mode != "retrieve_only" and eval_status == "ok":
                sys_p, usr_p = _build_reader_prompt(case, ctx_info["context"], task_mode=task_mode)

                # 1. Mandatory exact-model server max_model_len verification on pinned port!
                if backend == "vllm" and hasattr(llm_cli, "get_model_max_len"):
                    queried_max = llm_cli.get_model_max_len(port=call_port)
                    if queried_max is not None:
                        server_max_model_len = queried_max
                    if server_max_model_len is None:
                        input_truncation_violation = True
                        truncation_reasons.append("server_max_model_len_unavailable")
                        eval_status = "server_metadata_missing"
                        if strict_token_check:
                            raise RuntimeError(
                                f"STRICT TOKEN CHECK FAILED ({arm} | {case_id}): "
                                f"/v1/models did not return max_model_len for model={cfg.vllm_model!r} on port {call_port}"
                            )
                    else:
                        effective_window = min(context_window, server_max_model_len)

                # 2. Exact /tokenize precheck on the SAME pinned port
                if eval_status == "ok" and backend == "vllm" and hasattr(llm_cli, "count_tokens"):
                    tokenized_precheck = llm_cli.count_tokens(usr_p, system=sys_p, port=call_port, strict=False)
                    if tokenized_precheck is None or tokenized_precheck <= 0:
                        input_truncation_violation = True
                        truncation_reasons.append("tokenize_precheck_failed")
                        eval_status = "token_check_failed"
                        if strict_token_check:
                            raise RuntimeError(
                                f"STRICT TOKEN CHECK FAILED ({arm} | {case_id}): /tokenize unavailable on port {call_port}"
                            )
                    elif tokenized_precheck + max_gen_tokens > effective_window:
                        input_truncation_violation = True
                        truncation_reasons.append(
                            f"precheck_exceeds_window:{tokenized_precheck}+{max_gen_tokens}>{effective_window}"
                        )
                        eval_status = "input_over_window"
                        if strict_token_check:
                            raise ValueError(
                                f"SILENT TRUNCATION GUARD ({arm} | {case_id}): "
                                f"precheck={tokenized_precheck} + max_gen={max_gen_tokens} > effective_window={effective_window}"
                            )

                # 3. Run generation on the EXACT same pinned port (only when precheck & metadata passed!)
                if eval_status == "ok":
                    t_g0 = time.perf_counter()
                    if backend == "offline":
                        answer_text, finish_reason, usage = _run_offline_reader(case, ctx_info["context"], task_mode=task_mode)
                    else:
                        gen_kwargs: dict[str, Any] = {
                            "system": sys_p,
                            "temperature": 0.0,
                            "max_tokens": max_gen_tokens,
                            "json_mode": (task_mode == "mcq"),
                        }
                        if backend == "vllm":
                            gen_kwargs["port"] = call_port
                        answer_text, finish_reason, usage = llm_cli.generate_with_usage(usr_p, **gen_kwargs)
                    generate_ms = round((time.perf_counter() - t_g0) * 1000.0, 2)

                    usage_pt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                    usage_ct = usage.get("completion_tokens") if isinstance(usage, dict) else None

                    if backend != "offline":
                        if usage_pt is None or int(usage_pt) <= 0:
                            input_truncation_violation = True
                            truncation_reasons.append("missing_server_usage_prompt_tokens")
                            eval_status = "missing_usage"
                            if strict_token_check:
                                raise ValueError(
                                    f"STRICT TOKEN CHECK FAILED ({arm} | {case_id}): server omitted valid usage.prompt_tokens"
                                )
                        else:
                            prompt_tokens = int(usage_pt)
                            completion_tokens = int(usage_ct or 0)
                    else:
                        prompt_tokens = int(usage_pt or _approx_tokens(sys_p + usr_p))
                        completion_tokens = int(usage_ct or _approx_tokens(answer_text))

                    # 4. ZERO-TOLERANCE precheck vs generation usage match (catches even 200 -> 195!)
                    if tokenized_precheck is not None and prompt_tokens > 0:
                        expected_usage_pt = tokenized_precheck + allowed_token_bias
                        if prompt_tokens != expected_usage_pt:
                            input_truncation_violation = True
                            truncation_reasons.append(
                                f"prompt_token_mismatch:precheck={tokenized_precheck},usage={prompt_tokens},bias={allowed_token_bias}"
                            )
                            eval_status = "input_truncated_mismatch"
                            if strict_token_check:
                                raise ValueError(
                                    f"PROMPT TOKEN COUNT MISMATCH ({arm} | {case_id}): "
                                    f"precheck={tokenized_precheck} (bias={allowed_token_bias}) != usage.prompt_tokens={prompt_tokens}"
                                )

                    # 5. Effective window check on reported prompt_tokens
                    if prompt_tokens > 0 and (prompt_tokens + max_gen_tokens > effective_window):
                        input_truncation_violation = True
                        truncation_reasons.append(
                            f"usage_exceeds_window:{prompt_tokens}+{max_gen_tokens}>{effective_window}"
                        )
                        eval_status = "input_over_window"
                        if strict_token_check:
                            raise ValueError(
                                f"TOKEN WINDOW EXCEEDED ({arm} | {case_id}): "
                                f"prompt_tokens={prompt_tokens} + max_gen={max_gen_tokens} > effective_window={effective_window}"
                            )

                    # 6. Output length truncation handled separately from input truncation!
                    if finish_reason == "length":
                        output_length_truncated = True
                        if output_truncation_policy == "fail" and strict_token_check:
                            raise ValueError(
                                f"OUTPUT LENGTH TRUNCATED ({arm} | {case_id}): finish_reason='length' under fail policy"
                            )
                        if output_truncation_policy == "invalidate":
                            eval_status = "output_truncated"

                    if task_mode == "mcq" and eval_status == "ok":
                        pred_choice = parse_mcq_choice(answer_text)
                        if pred_choice is None:
                            eval_status = "invalid_mcq_format"

            is_correct: bool | None = None
            gold_letter: str | None = None
            if task_mode == "mcq" and gold_map and case_id in gold_map:
                gold_letter = str(gold_map[case_id]["gold_letter"]).strip().upper()
                is_correct = (pred_choice == gold_letter) if eval_status == "ok" else False

            rows_for_case[arm] = {
                "case_id": case_id,
                "arm": arm,
                "selected_source_ids": ctx_info["selected_source_ids"],
                "context_chars": ctx_info["context_chars"],
                "evidence_tokens": evidence_tokens,
                "evidence_budget_violation": evidence_budget_violation,
                "expansion_ops": expansion_ops,
                "write_ms": arm_write_ms,
                "retrieve_ms": retrieve_ms,
                "generate_ms": generate_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokenized_precheck": tokenized_precheck,
                "server_max_model_len": server_max_model_len,
                "effective_window": effective_window,
                "finish_reason": finish_reason,
                "input_truncation_violation": input_truncation_violation,
                "output_length_truncated": output_length_truncated,
                "truncation_violation": input_truncation_violation,
                "truncation_reasons": truncation_reasons,
                "eval_status": eval_status,
                "answer": answer_text,
                "pred_choice": pred_choice,
                "gold_letter": gold_letter,
                "is_correct": is_correct,
                **extra_meta,
            }

        same_seeds_val: bool | None = None
        if "3b_group" in seeds_by_arm and "arm_4_graph" in seeds_by_arm:
            same_seeds_val = (seeds_by_arm["3b_group"] == seeds_by_arm["arm_4_graph"])
        if backend != "offline" and task_mode == "mcq":
            print(
                f"[done {idx + 1}/{len(cases)}] {case_id}: "
                + ", ".join(f"{a}={rows_for_case[a]['pred_choice']}/{'OK' if rows_for_case[a]['is_correct'] else 'X'}" for a in arms),
                flush=True,
            )
        elif backend != "offline" and task_mode != "retrieve_only":
            print(
                f"[done {idx + 1}/{len(cases)}] {case_id}: "
                + ", ".join(f"{a}={len(rows_for_case[a].get('answer', ''))}ch" for a in arms),
                flush=True,
            )
        return idx, case_id, rows_for_case, (shared_bank_hash or None), case_bank_stats, same_seeds_val

    eff_workers = max(1, int(workers))
    if eff_workers > 1 and len(cases) > 1:
        with ThreadPoolExecutor(max_workers=min(eff_workers, len(cases))) as ex:
            case_results = list(ex.map(lambda pair: _process_one_case(pair[0], pair[1]), enumerate(cases)))
    else:
        case_results = [_process_one_case(idx, case) for idx, case in enumerate(cases)]

    case_results.sort(key=lambda x: x[0])
    for _, case_id, rows_for_case, sb_hash, cb_stats, same_seeds_val in case_results:
        for arm in arms:
            per_arm_rows[arm].append(rows_for_case[arm])
        if sb_hash:
            bank_hashes[case_id] = sb_hash
        if cb_stats is not None:
            bank_stats_by_case[case_id] = cb_stats
        if same_seeds_val is not None:
            same_seeds_checks[case_id] = same_seeds_val

    # PERSIST PER-ARM PREDICTIONS IMMEDIATELY BEFORE RUNNING JUDGE (so Judge transport errors NEVER lose predictions!)
    for arm, rows in per_arm_rows.items():
        (out_dir / f"predictions_{arm}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

    # PAL-Bench Official G-Score Judge (respects `eval_status`, resilient to transport errors, incremental save!)
    blind_judge_summary: dict[str, dict[str, Any]] = {}
    judge_prompt_sha256 = hashlib.sha256(
        (PAL_OFFICIAL_SINGLE_JUDGE_SYSTEM if pal_judge_protocol == "official_single" else PAL_BLIND_MULTI_ARM_JUDGE_SYSTEM).encode("utf-8")
    ).hexdigest()

    if run_blind_judge and task_mode in ("pal_rr", "open_qa") and gold_map and judge_cli is not None:
        blind_records: list[dict[str, Any]] = []
        valid_scores: dict[str, list[float]] = {a: [] for a in arms}
        judge_failures: dict[str, int] = {a: 0 for a in arms}
        judge_skipped_invalid: dict[str, int] = {a: 0 for a in arms}
        judge_scores_path = out_dir / "blind_judge_scores.json"

        for c_idx, case in enumerate(cases):
            cid = str(case.get("case_id", f"case_{c_idx:04d}"))
            lcid = str(case.get("legacy_case_id", ""))
            g = gold_map.get(cid) or (gold_map.get(lcid) if lcid else None)
            if not g:
                raise ValueError(f"PAL BLIND JUDGE MISSING GOLD for case={cid!r} (legacy={lcid!r})")

            req_1, req_2 = _split_pal_gold_requirements(g)
            rng = random.Random(20261130 + c_idx)
            shuffled_arms = list(arms)
            rng.shuffle(shuffled_arms)
            sys_map = {f"System_{chr(65 + k)}": a for k, a in enumerate(shuffled_arms)}

            unblinded: dict[str, Any] = {}
            eligible_labels: list[tuple[str, str]] = []
            for label, arm_name in sys_map.items():
                row = per_arm_rows[arm_name][c_idx]
                if row["eval_status"] != "ok":
                    # CRITICAL: NEVER send invalidated/truncated/failed outputs to Judge!
                    judge_skipped_invalid[arm_name] += 1
                    unblinded[arm_name] = {
                        "label": label,
                        "score": None,
                        "judge_status": f"skipped_{row['eval_status']}",
                    }
                else:
                    eligible_labels.append((label, arm_name))

            if pal_judge_protocol == "official_single":
                def _grade_single(item: tuple[str, str]) -> tuple[str, str, float | None, str, dict[str, Any] | None]:
                    lbl, aname = item
                    ans = per_arm_rows[aname][c_idx]["answer"]
                    j_prompt = (
                        f"User Query: {case['query']}\n"
                        f"Ground-Truth Requirement 1 (req_1): {req_1}\n"
                        f"Ground-Truth Requirement 2 (req_2): {req_2}\n\n"
                        f"### Assistant Restated Requirements ({lbl})\n{ans}"
                    )
                    try:
                        j_txt, _ = judge_cli.generate(
                            j_prompt,
                            system=PAL_OFFICIAL_SINGLE_JUDGE_SYSTEM,
                            temperature=0.0,
                            max_tokens=400,
                            json_mode=True,
                        )
                        j_obj = extract_json_object(j_txt)
                        sc, j_status = _parse_pal_judge_entry(j_obj)
                    except Exception as exc:
                        j_obj = None
                        sc, j_status = None, f"transport_error:{type(exc).__name__}:{exc}"
                    return lbl, aname, sc, j_status, j_obj

                if eff_workers > 1 and len(eligible_labels) > 1:
                    with ThreadPoolExecutor(max_workers=min(eff_workers, len(eligible_labels))) as ex:
                        graded_list = list(ex.map(_grade_single, eligible_labels))
                else:
                    graded_list = [_grade_single(it) for it in eligible_labels]

                for label, arm_name, sc, j_status, j_obj in graded_list:
                    if sc is None:
                        judge_failures[arm_name] += 1
                        unblinded[arm_name] = {"label": label, "score": None, "judge_status": j_status}
                    else:
                        valid_scores[arm_name].append(sc)
                        unblinded[arm_name] = {
                            "label": label,
                            "req_1": j_obj["req_1"],  # type: ignore[index]
                            "req_2": j_obj["req_2"],  # type: ignore[index]
                            "score": sc,
                            "judge_status": "ok",
                            "reason": j_obj.get("reason", ""),  # type: ignore[union-attr]
                        }
            elif eligible_labels:
                blocks = [f"### {label}\n{per_arm_rows[arm_name][c_idx]['answer']}" for label, arm_name in eligible_labels]
                j_prompt = (
                    f"User Query: {case['query']}\n"
                    f"Ground-Truth Requirement 1 (req_1): {req_1}\n"
                    f"Ground-Truth Requirement 2 (req_2): {req_2}\n\n"
                    + "\n\n".join(blocks)
                )
                try:
                    j_txt, _ = judge_cli.generate(
                        j_prompt,
                        system=PAL_BLIND_MULTI_ARM_JUDGE_SYSTEM,
                        temperature=0.0,
                        max_tokens=800,
                        json_mode=True,
                    )
                    j_obj = extract_json_object(j_txt)
                    transport_err = None
                except Exception as exc:
                    j_obj = None
                    transport_err = f"transport_error:{type(exc).__name__}:{exc}"

                for label, arm_name in eligible_labels:
                    if transport_err is not None:
                        judge_failures[arm_name] += 1
                        unblinded[arm_name] = {"label": label, "score": None, "judge_status": transport_err}
                        continue
                    entry = j_obj.get(label) if isinstance(j_obj, dict) else None
                    sc, j_status = _parse_pal_judge_entry(entry)
                    if sc is None:
                        judge_failures[arm_name] += 1
                        unblinded[arm_name] = {"label": label, "score": None, "judge_status": j_status}
                    else:
                        valid_scores[arm_name].append(sc)
                        unblinded[arm_name] = {
                            "label": label,
                            "req_1": entry["req_1"],
                            "req_2": entry["req_2"],
                            "score": sc,
                            "judge_status": "ok",
                            "reason": entry.get("reason", ""),
                        }

            blind_records.append({"case_id": cid, "protocol": pal_judge_protocol, "mapping": sys_map, "scores": unblinded})
            # Persist incrementally after every case so partial scores survive crashes!
            judge_scores_path.write_text(json.dumps(blind_records, ensure_ascii=False, indent=2), encoding="utf-8")

        n_total = len(cases)
        for a in arms:
            vs = valid_scores[a]
            blind_judge_summary[a] = {
                "protocol": pal_judge_protocol,
                "judge_prompt_sha256": judge_prompt_sha256,
                "valid_graded_mean": round(sum(vs) / len(vs), 2) if vs else None,
                "strict_zero_imputed_mean": round(sum(vs) / n_total, 2) if n_total else None,
                "judge_valid_count": len(vs),
                "judge_skipped_invalid": judge_skipped_invalid[a],
                "judge_failures": judge_failures[a],
                "frozen_denominator": n_total,
            }

    # Aggregate summary metrics per arm
    arm_summaries: dict[str, Any] = {}
    all_same_seeds = bool(same_seeds_checks) and all(same_seeds_checks.values())
    for arm, rows in per_arm_rows.items():
        n_total = len(rows)
        graded = [r for r in rows if r["is_correct"] is not None]
        correct_n = sum(1 for r in graded if r["is_correct"])
        valid_mcq_rows = [r for r in rows if r["eval_status"] == "ok" and r["is_correct"] is not None]
        invalid_mcq = sum(1 for r in rows if task_mode == "mcq" and r["eval_status"] == "invalid_mcq_format")
        in_trunc_n = sum(1 for r in rows if r["input_truncation_violation"])
        out_trunc_n = sum(1 for r in rows if r["output_length_truncated"])
        ev_viol_n = sum(1 for r in rows if r["evidence_budget_violation"])
        ev_toks = [r["evidence_tokens"] for r in rows if r["evidence_tokens"] is not None]
        ret_ms_list = [r["retrieve_ms"] for r in rows]
        gen_ms_list = [r["generate_ms"] for r in rows]
        ptok_list = [r["prompt_tokens"] for r in rows]
        ops_list = [r["expansion_ops"] for r in rows]

        arm_hashes = {r.get("bank_content_sha256") for r in rows if r.get("bank_content_sha256")}
        pool_verified = (
            arm in ("3b_group", "arm_4_graph")
            and bool(bank_hashes)
            and all(r.get("bank_content_sha256") == bank_hashes.get(r["case_id"]) for r in rows)
            and (all_same_seeds if ("3b_group" in arms and "arm_4_graph" in arms) else True)
        )

        arm_summaries[arm] = {
            "n_cases": n_total,
            "frozen_denominator": n_total,
            "mcq_accuracy": round(correct_n / n_total, 4) if (graded and n_total) else None,
            "mcq_valid_only_accuracy": round(sum(1 for r in valid_mcq_rows if r["is_correct"]) / len(valid_mcq_rows), 4) if valid_mcq_rows else None,
            "mcq_correct": correct_n if graded else None,
            "mcq_graded": len(graded),
            "mcq_invalid_format": invalid_mcq if task_mode == "mcq" else None,
            "blind_judge": blind_judge_summary.get(arm),
            "mean_prompt_tokens": round(sum(ptok_list) / len(ptok_list), 1) if ptok_list else 0.0,
            "p95_prompt_tokens": _percentile([float(x) for x in ptok_list], 95),
            "max_evidence_tokens": max(ev_toks) if ev_toks else None,
            "evidence_budget_violations": ev_viol_n,
            "input_truncation_violations": in_trunc_n,
            "output_length_truncations": out_trunc_n,
            "truncation_violations": in_trunc_n,
            "token_verification_passed": (in_trunc_n == 0 and ev_viol_n == 0),
            "mean_expansion_ops": round(sum(ops_list) / len(ops_list), 2) if ops_list else 0.0,
            "retrieve_ms_p50": _percentile(ret_ms_list, 50),
            "retrieve_ms_p95": _percentile(ret_ms_list, 95),
            "generate_ms_p50": _percentile(gen_ms_list, 50),
            "generate_ms_p95": _percentile(gen_ms_list, 95),
            "same_pool_verified": pool_verified,
            "same_seeds_verified": all_same_seeds if arm in ("3b_group", "arm_4_graph") else None,
            "unique_bank_hashes": len(arm_hashes),
        }

    v4_telemetry: dict[str, Any] = {}
    if bank_stats_by_case:
        vals = list(bank_stats_by_case.values())
        tot_units = sum(v["raw_units"] for v in vals)
        tot_wcalls = sum(v["writer_llm_calls"] for v in vals)
        tot_ccalls = sum(v["comparator_llm_calls"] for v in vals)
        tot_pairs = sum(v["scope_pairs_compared"] for v in vals)
        tot_orth = sum(v["scope_pairs_orthogonal"] for v in vals)
        tot_bridge = sum(v["bridge_candidates_verified"] for v in vals)
        v4_telemetry = {
            "total_raw_units": tot_units,
            "total_writer_llm_calls": tot_wcalls,
            "writer_call_compression_ratio": round(tot_units / tot_wcalls, 2) if tot_wcalls else None,
            "total_comparator_llm_calls": tot_ccalls,
            "total_scope_pairs_compared": tot_pairs,
            "total_scope_pairs_orthogonal": tot_orth,
            "orthogonal_filter_rate": round(tot_orth / tot_pairs, 4) if tot_pairs else None,
            "comparator_pairs_per_call": round(tot_pairs / tot_ccalls, 2) if tot_ccalls else None,
            "total_bridge_candidates_verified": tot_bridge,
            "mean_active_atoms": round(sum(v["active_atoms"] for v in vals) / len(vals), 2),
            "mean_active_nodes": round(sum(v["active_nodes"] for v in vals) / len(vals), 2),
            "mean_derived_nodes": round(sum(v["derived_nodes"] for v in vals) / len(vals), 2),
            "mean_scope_edges": round(sum(v["scope_edges"] for v in vals) / len(vals), 2),
        }

    summary = {
        "version": "du-dhg-v4.1",
        "benchmark": benchmark,
        "split": split,
        "backend": backend,
        "model_id": model_id,
        "retriever_backend": eff_retriever,
        "ingest_mode": ingest_mode,
        "use_semantic_comparator": use_semantic_comparator,
        "task_mode": task_mode,
        "pal_judge_protocol": pal_judge_protocol if run_blind_judge else None,
        "disable_bridge": disable_bridge,
        "context_window": context_window,
        "allowed_token_bias": allowed_token_bias,
        "max_context_chars": cfg.max_context_chars,
        "evidence_token_budget": evidence_token_budget,
        "output_truncation_policy": output_truncation_policy,
        "n_cases": len(cases),
        "arms": arm_summaries,
        "v4_telemetry": v4_telemetry,
        "bank_stats": bank_stats_by_case,
        "bank_content_hashes": bank_hashes,
        "same_seeds_3b_vs_graph": same_seeds_checks,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Gate 0 / Gate 2 DU-DHG v4.1 benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL visible cases.")
    parser.add_argument("--options", type=Path, default=None, help="Optional separate MCQ options JSON mapping case_id -> options.")
    parser.add_argument("--gold", type=Path, default=None, help="Optional separate gold JSON mapping case_id -> label.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write predictions and summary.")
    parser.add_argument("--bank-cache-dir", type=Path, default=None, help="Optional content-addressed bank cache dir.")
    parser.add_argument("--quarantine-manifest", type=Path, default=None, help="JSON manifest of quarantined dev/exposed IDs.")
    parser.add_argument("--allowed-manifest", type=Path, default=None, help="Frozen allowlist JSON of permitted holdout case IDs (+ optional snapshot hashes).")
    parser.add_argument("--expected-case-count", type=int, default=None, help="Optional strict expected case count (e.g. 60).")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional case limit for split='dev' smoke runs (forbidden in holdout).")
    parser.add_argument("--backend", choices=("vllm", "api", "codex_cli", "offline"), default="vllm")
    parser.add_argument("--retriever-backend", choices=("auto", "service", "local"), default="auto")
    parser.add_argument("--codex-bin", type=str, default=None, help="Optional path to local codex CLI binary.")
    parser.add_argument("--codex-home", type=str, default=None, help="Optional CODEX_HOME directory (e.g. ~/.codex-cli for relay config).")
    parser.add_argument("--codex-model", type=str, default=None, help="Optional model override passed to `codex exec -m`.")
    parser.add_argument("--codex-reasoning-effort", type=str, default="low", help="Codex reasoning effort (low/medium/high).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent case/judge worker threads (default 1).")
    parser.add_argument("--judge-backend", choices=("same", "vllm", "api", "codex_cli"), default="same")
    parser.add_argument("--judge-model", type=str, default=None, help="Optional dedicated Judge model ID.")
    parser.add_argument("--judge-base-url", type=str, default=None, help="Dedicated Judge URL (http://host:port for vLLM or OpenAI base URL).")
    parser.add_argument("--pal-judge-protocol", choices=("official_single", "blind_multi_arm"), default="official_single")
    parser.add_argument("--benchmark", choices=("pal", "persona", "locomo_plus", "unified"), default="unified")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--task-mode", choices=("mcq", "pal_rr", "open_qa", "retrieve_only"), default="mcq")
    parser.add_argument(
        "--arms",
        type=str,
        default="query_only,raw_rag,3b_group,arm_4_graph",
        help="Comma-separated arms from: " + ",".join(SUPPORTED_ARMS),
    )
    parser.add_argument("--disable-bridge", action="store_true", help="Ablate Mode-A pre-write bridging.")
    parser.add_argument("--bridge-verify-cap", type=int, default=None, help="Optional cap on bridge verifier calls per window/unit.")
    parser.add_argument("--ingest-mode", choices=("unit", "session"), default="unit", help="Write granularity: per-unit or v4 session-window batching.")
    parser.add_argument("--session-batch-max-chars", type=int, default=6000, help="Max characters per v4 session-batch writer window.")
    parser.add_argument("--use-semantic-comparator", action="store_true", help="Enable v4.1 1-to-M batched LLM SemanticScopeComparator.")
    parser.add_argument("--log-writer-traces", action="store_true", help="Export writer traces for Hook 1 distillation.")
    parser.add_argument("--allow-diagnostic-overrides", action="store_true", help="Allow structured_override/external query_scope in dev diagnostics ONLY.")
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--evidence-token-budget", type=int, default=None, help="Real online evidence token budget (e.g. 1500, 3000, 6000).")
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--frozen-server-max-len", type=int, default=None, help="Optional frozen deployment max_model_len metadata when /v1/models is restricted.")
    parser.add_argument("--allowed-token-bias", type=int, default=0, help="Explicit documented constant offset between /tokenize and usage.prompt_tokens (default 0 = exact match).")
    parser.add_argument("--max-gen-tokens", type=int, default=512)
    parser.add_argument("--strict-token-check", action="store_true", help="Fail closed on missing max_len, /tokenize failure, missing usage, ANY count mismatch, or overflow.")
    parser.add_argument("--output-truncation-policy", choices=("fail", "invalidate", "keep"), default="invalidate")
    parser.add_argument("--run-blind-judge", action="store_true", help="Run PAL G-Score judge on pal_rr/open_qa arms.")
    args = parser.parse_args()

    cases = _load_cases(args.input)
    if args.max_cases is not None:
        if args.split == "holdout":
            raise ValueError("DATA CONTRACT VIOLATION: `--max-cases` is forbidden in `split='holdout'`!")
        cases = cases[: max(0, int(args.max_cases))]
    if args.options and args.options.exists():
        opt_map = json.loads(args.options.read_text(encoding="utf-8"))
        for c in cases:
            cid = str(c.get("case_id", ""))
            entry = opt_map.get(cid)
            if isinstance(entry, dict):
                c["options"] = entry["options"] if isinstance(entry.get("options"), dict) else entry
    gold_map = json.loads(args.gold.read_text(encoding="utf-8")) if args.gold and args.gold.exists() else None
    allowed_ids, allowed_snaps = _load_allowed_manifest(args.allowed_manifest) if args.allowed_manifest else (None, None)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    judge_override = (
        _build_judge_client(
            args.judge_backend,
            args.judge_model,
            args.judge_base_url,
            codex_bin=args.codex_bin,
            codex_home=args.codex_home,
            codex_reasoning_effort=args.codex_reasoning_effort,
        )
        if args.judge_backend != "same"
        else None
    )

    summary = run_benchmark_suite(
        cases,
        arms=arms,
        out_dir=args.out_dir,
        backend=args.backend,
        retriever_backend=args.retriever_backend,
        task_mode=args.task_mode,
        benchmark=args.benchmark,
        split=args.split,
        disable_bridge=args.disable_bridge,
        bridge_verify_cap=args.bridge_verify_cap,
        ingest_mode=args.ingest_mode,
        session_batch_max_chars=args.session_batch_max_chars,
        use_semantic_comparator=args.use_semantic_comparator,
        log_writer_traces=args.log_writer_traces,
        codex_bin=args.codex_bin,
        codex_home=args.codex_home,
        codex_model=args.codex_model,
        codex_reasoning_effort=args.codex_reasoning_effort,
        workers=args.workers,
        bank_cache_dir=args.bank_cache_dir,
        gold_map=gold_map,
        max_context_chars=args.max_context_chars,
        evidence_token_budget=args.evidence_token_budget,
        context_window=args.context_window,
        frozen_server_max_len=args.frozen_server_max_len,
        allowed_token_bias=args.allowed_token_bias,
        max_gen_tokens=args.max_gen_tokens,
        strict_token_check=args.strict_token_check,
        output_truncation_policy=args.output_truncation_policy,
        run_blind_judge=args.run_blind_judge,
        pal_judge_protocol=args.pal_judge_protocol,
        allow_diagnostic_overrides=args.allow_diagnostic_overrides,
        quarantine_manifest_path=args.quarantine_manifest,
        allowed_manifest_ids=allowed_ids,
        allowed_snapshot_hashes=allowed_snaps,
        expected_case_count=args.expected_case_count,
        judge_client_override=judge_override,
    )
    print(json.dumps({"arms": summary["arms"], "v4_telemetry": summary["v4_telemetry"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
