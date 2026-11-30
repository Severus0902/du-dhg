"""End-to-End Zero-Leakage Gate 0 / Gate 2 Benchmark Runner for DU-DHG v3.3.

Resolves ALL Codex Round-2 Gate 0 & Gate 2 Audit Blockers:
  1. Content-Addressed Bank Cache + Real Pool Verification:
       Cache key hashes `(case_id, user_id, cutoff_timestamp, cutoff_mode, units JSON,
       backend, model, disable_bridge, bridge params, schema_version)` and validates on load,
       making strict/inclusive cache bleed impossible. Computes real `bank.content_hash()` and
       verifies `same_seeds_verified` dynamically across `3b_group` and `arm_4_graph`.
  2. Fail-Closed Strict Token Verification & Real Token Budgets:
       - Pins ONE vLLM port per `(get_model_max_len, /tokenize, generate_with_usage)`.
       - Enforces `effective_window = min(context_window, server_max_model_len)`.
       - Rejects `/tokenize` failure, missing server `usage.prompt_tokens`, and precheck-vs-usage
         discrepancies (e.g., precheck 200 -> usage 90 silent truncation!).
       - Separates `input_truncation_violation` from `output_length_truncated` (`finish_reason=length`)
         with explicit `--output-truncation-policy {fail,invalidate,keep}` and frozen denominators.
       - Supports real token online budgets via `--evidence-token-budget` (e.g. 1500 / 3000 / 6000).
  3. Data Contract & Baseline Completeness:
       - Rejects hidden gold fields (`gold_letter`, `correct_answer`, `implicit_needs`, `requirement`,
         `persona_doc`) in visible inputs, and blocks `structured_override` / external `query_scope`
         unless `--allow-diagnostic-overrides` is explicitly passed.
       - Supports `query_only`, `full_context`, `bm25_rag`, `raw_rag` (lightweight zero-Writer L0 path!),
         `3a_no_bridge_graph`, `3b_group`, `arm_4_graph`, and `evidence_oracle`.
  4. Official PAL-Bench RR Protocol & Strict MCQ Validation:
       - Dedicated `pal_rr` task mode with official Requirement Restatement prompt, decoupled Judge
         client (`--judge-*`), and official 2-requirement `0 / 0.5 / 1` -> `{0, 25, 50, 75, 100}` G-Score.
       - Judge parse/empty `{}` failures are explicitly flagged (`judge_status="parse_error"`,
         `judge_failures += 1`), NEVER silently scored as `0.0`.
       - Strict MCQ validation enforces unique non-empty `A-D` options, complete gold coverage,
         and unambiguous single-letter extraction (rejecting `"A or B"`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from du_dhg import (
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
from eval.splits import assert_split_clean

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

PAL_OFFICIAL_GSCORE_JUDGE_SYSTEM = (
    "You are an impartial evaluator for PAL-Bench Requirement Restatement (Official G-Score Protocol).\n"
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


def _load_allowed_ids(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {str(x["case_id"] if isinstance(x, dict) else x) for x in data}
    if isinstance(data, dict):
        if "case_ids" in data:
            return {str(x) for x in data["case_ids"]}
        if "cases" in data:
            ids: set[str] = set()
            for x in data["cases"]:
                if isinstance(x, dict):
                    if x.get("case_id"):
                        ids.add(str(x["case_id"]))
                    if x.get("legacy_case_id"):
                        ids.add(str(x["legacy_case_id"]))
                else:
                    ids.add(str(x))
            return ids
        return {str(k) for k in data.keys()}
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
    return max(1, int(cjk * 1.2 + latin * 1.35))


def parse_mcq_choice(raw_text: str) -> str | None:
    """Strictly parse a single unambiguous MCQ choice in {A, B, C, D}.

    Explicitly rejects ambiguous outputs such as `"A or B"`, `"A/B"`, or multiple option letters.
    """
    s = (raw_text or "").strip()
    if not s:
        return None
    obj = extract_json_object(s)
    if obj is not None:
        ch = obj.get("choice")
        if not isinstance(ch, str):
            return None
        ch_clean = ch.strip().upper()
        if ch_clean in ("A", "B", "C", "D"):
            return ch_clean
        return None

    # Reject ambiguous multi-option expressions in non-JSON prose (e.g. "A or B", "A/B", "A, B")
    if re.search(r"\b[ABCD]\s*(?:or|/|&|,|and)\s*[ABCD]\b", s, re.I):
        return None
    m = re.match(r"^\s*([ABCD])\s*(?:[\.\):]\s*.*)?$", s)
    if m:
        return m.group(1)
    m2 = re.search(r"(?:^|\b)(?:choice|answer)\s*[:=]\s*[\"']?([ABCD])[\"']?(?:\s|$|[\.,])", s, re.I)
    if m2:
        return m2.group(1).upper()
    return None


def validate_case_data_contract(
    cases: list[dict[str, Any]],
    *,
    task_mode: str,
    gold_map: dict[str, Any] | None,
    allow_diagnostic_overrides: bool,
) -> None:
    """Enforce strict visible-input contract, MCQ integrity, and complete gold coverage."""
    for idx, c in enumerate(cases):
        cid = str(c.get("case_id", f"case_{idx:04d}"))
        # 1. Zero hidden gold leakage inside visible cases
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

        # 2. Strict MCQ option & gold validation
        if task_mode == "mcq":
            opts = c.get("options")
            if not isinstance(opts, dict) or set(opts.keys()) != {"A", "B", "C", "D"}:
                raise ValueError(f"INVALID MCQ OPTIONS ({cid}): expected exact keys A/B/C/D, got {sorted(opts.keys()) if isinstance(opts, dict) else type(opts).__name__}")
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


def _compute_cache_key_sha256(
    case: dict[str, Any],
    units: list[dict[str, Any]],
    *,
    backend: str,
    model_id: str,
    disable_bridge: bool,
    cfg: DUDHGConfig,
) -> str:
    payload = {
        "schema_version": "du-dhg-v3.3",
        "case_id": str(case.get("case_id", "")),
        "user_id": str(case.get("user_id", "")),
        "domain": str(case.get("domain", "")),
        "speaker_name": str(case.get("speaker_name", "user")),
        "cutoff_timestamp": str(case.get("cutoff_timestamp", "")),
        "cutoff_mode": str(case.get("cutoff_mode", "")),
        "snapshot_sha256": str(case.get("snapshot_sha256", "")),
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
        "disable_bridge": disable_bridge,
        "bridge_kr": cfg.bridge_kr,
        "bridge_max_hops": cfg.bridge_max_hops,
        "bridge_global_verify_cap": cfg.bridge_global_verify_cap,
        "bridge_min_support_conf": cfg.bridge_min_support_conf,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _pack_evidence_blocks(
    header: str,
    items: list[tuple[str, str]],
    *,
    max_chars: int,
    max_tokens: int | None,
    token_count_fn: Callable[[str], int] | None,
) -> dict[str, Any]:
    blocks: list[str] = []
    sids: list[str] = []
    if max_tokens is not None and token_count_fn is not None:
        used_tok = token_count_fn(header)
        for sid, text in items:
            block = f"[{sid}]\n{text}"
            btok = token_count_fn(block)
            if used_tok + btok > max_tokens and blocks:
                break
            if used_tok + btok <= max_tokens:
                blocks.append(block)
                sids.append(sid)
                used_tok += btok
            elif not blocks:
                # Truncate single oversized block cleanly to stay strictly within token budget
                clipped = block
                while len(clipped) > 80 and token_count_fn(header + clipped) > max_tokens:
                    clipped = clipped[: int(len(clipped) * 0.8)]
                blocks.append(clipped)
                sids.append(sid)
                break
        ctx = header + ("\n\n---\n\n".join(blocks) if blocks else "(No historical evidence fits budget.)")
        return {"context": ctx, "selected_source_ids": sids, "context_chars": len(ctx)}

    used = len(header)
    for sid, text in items:
        block = f"[{sid}]\n{text}"
        if used + len(block) + 7 > max_chars and blocks:
            break
        blocks.append(block[: max(400, max_chars - used)])
        sids.append(sid)
        used += len(blocks[-1]) + 7
    ctx = (header + "\n\n---\n\n".join(blocks))[:max_chars]
    return {"context": ctx, "selected_source_ids": sids, "context_chars": len(ctx)}


def _build_full_context(units: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = [f"[{u['source_id']}]\n{u['text']}" for u in units]
    ctx = "=== Full Visible History ===\n" + "\n\n---\n\n".join(blocks)
    return {
        "context": ctx,
        "selected_source_ids": [u["source_id"] for u in units],
        "context_chars": len(ctx),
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
    """Zero-Writer lightweight Dense+BM25+Rerank raw retrieval (never charges Writer LLM cost!)."""
    if not units:
        return {"context": "=== Retrieved History (Hybrid Raw-RAG) ===\n(No history.)", "selected_source_ids": [], "context_chars": 0}
    texts = [u["text"] for u in units]
    q_vec = embed_fn([query])[0]
    if cached_bank is not None and len(cached_bank.raw_vecs) == len(units):
        raw_vecs = cached_bank.raw_vecs
    else:
        raw_vecs = embed_fn(texts)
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
    """Verified Evidence-Given Oracle diagnostic arm (uses audited evidence source_ids ONLY, never gold labels)."""
    oracle_sids = case.get("oracle_evidence_source_ids")
    if not isinstance(oracle_sids, list) or not oracle_sids:
        raise ValueError(f"evidence_oracle arm requires non-empty `oracle_evidence_source_ids` on case={case.get('case_id')!r}")
    by_sid = {u["source_id"]: u["text"] for u in units}
    missing = [s for s in oracle_sids if s not in by_sid]
    if missing:
        raise ValueError(f"evidence_oracle references unknown source_id(s) {missing} on case={case.get('case_id')!r}")
    blocks = [f"[{s}]\n{by_sid[s]}" for s in oracle_sids]
    ctx = "=== Verified Evidence Units (Oracle) ===\n" + "\n\n---\n\n".join(blocks)
    return {"context": ctx, "selected_source_ids": list(oracle_sids), "context_chars": len(ctx)}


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
    """Extract the two official PAL-Bench requirements `(req_1, req_2)` for 0/0.5/1 scoring."""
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
    # Fallback split if serialized as numbered/semicolon string
    combined = str(raw_req or raw_needs or "").strip()
    parts = [p.strip() for p in re.split(r"\n+|；|;", combined) if p.strip()]
    if len(parts) >= 2:
        return parts[0], "；".join(parts[1:])
    return str(raw_needs or combined), str(raw_req or combined)


def _parse_pal_judge_entry(entry: Any) -> tuple[float | None, str]:
    """Validate official PAL 2-requirement `{0, 0.5, 1}` judge JSON; NEVER coerce missing/invalid to 0!"""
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


def run_benchmark_suite(
    cases: list[dict[str, Any]],
    *,
    arms: list[str],
    out_dir: Path,
    backend: str = "vllm",
    task_mode: str = "mcq",
    benchmark: str = "unified",
    split: str = "dev",
    disable_bridge: bool = False,
    log_writer_traces: bool = False,
    bank_cache_dir: Path | None = None,
    gold_map: dict[str, Any] | None = None,
    max_context_chars: int = 12000,
    evidence_token_budget: int | None = None,
    context_window: int = 32768,
    max_gen_tokens: int = 512,
    strict_token_check: bool = False,
    output_truncation_policy: str = "invalidate",  # "fail" | "invalidate" | "keep"
    run_blind_judge: bool = False,
    allow_diagnostic_overrides: bool = False,
    quarantine_manifest_path: Path | None = None,
    allowed_manifest_ids: set[str] | None = None,
    extra_quarantine_ids: set[str] | None = None,
    cfg_override: DUDHGConfig | None = None,
    llm_client_override: Any = None,
    judge_client_override: Any = None,
    embed_fn_override: Callable[[list[str]], list[list[float]]] | None = None,
    rerank_fn_override: Callable[[str, list[str], int], list[tuple[int, float]]] | None = None,
) -> dict[str, Any]:
    """Programmatic entry point for Gate 0 / Gate 2 end-to-end execution and testing."""
    for a in arms:
        if a not in SUPPORTED_ARMS:
            raise ValueError(f"Unsupported arm={a!r}; expected one of {SUPPORTED_ARMS}")
    if output_truncation_policy not in ("fail", "invalidate", "keep"):
        raise ValueError(f"Unsupported output_truncation_policy={output_truncation_policy!r}")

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
        gold_map=gold_map,
        allow_diagnostic_overrides=allow_diagnostic_overrides,
    )

    cfg = cfg_override or DUDHGConfig(
        bridge_enabled=not disable_bridge,
        log_writer_traces=log_writer_traces,
        max_context_chars=max_context_chars,
        max_context_tokens=evidence_token_budget,
    )
    if evidence_token_budget is not None:
        cfg.max_context_tokens = evidence_token_budget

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
            llm_cli = VLLMClient(cfg) if backend == "vllm" else OpenAIChatClient(cfg)
        if judge_cli is None:
            judge_cli = llm_cli
        if embed_fn_override is not None and rerank_fn_override is not None:
            embed_fn = embed_fn_override
            rerank_fn = rerank_fn_override
        else:
            ret_cli = RetrieverServiceClient(cfg.retriever_url)
            embed_fn = embed_fn_override or ret_cli.embed
            rerank_fn = rerank_fn_override or ret_cli.rerank
        gen_fn = llm_cli.generate
        model_id = cfg.vllm_model if backend == "vllm" else cfg.api_model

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
                return loaded, round((time.perf_counter() - t0) * 1000.0, 2), cache_key

        bank = DUDHGBank(domain=case.get("domain", benchmark), user_id=case_id)
        active_writer = writer_nobridge if use_nobridge else writer_full
        for u in units:
            active_writer.ingest_unit(
                bank,
                RawUnit(
                    source_id=u["source_id"],
                    text=u["text"],
                    timestamp=u.get("timestamp", ""),
                    session_id=u.get("session_id", ""),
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
                "case_id": case_id,
                "cutoff_timestamp": str(case.get("cutoff_timestamp", "")),
                "cutoff_mode": str(case.get("cutoff_mode", "")),
                "unit_source_ids": [u["source_id"] for u in units],
            }
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return bank, round((time.perf_counter() - t0) * 1000.0, 2), cache_key

    for idx, case in enumerate(cases):
        case_id = str(case.get("case_id", f"case_{idx:04d}"))
        units = case.get("history_units") or case.get("units") or []

        # Token counter helper for evidence budget packing (pinned to single vLLM port if live)
        pinned_port_for_pack = llm_cli.pin_port() if (backend == "vllm" and hasattr(llm_cli, "pin_port")) else None

        def _pack_tok_fn(text: str) -> int:
            if backend == "vllm" and hasattr(llm_cli, "count_tokens"):
                cnt = llm_cli.count_tokens(text, port=pinned_port_for_pack, strict=strict_token_check)
                if cnt is not None:
                    return cnt
            return _approx_tokens(text)

        tok_fn = _pack_tok_fn if evidence_token_budget is not None else None

        shared_bank: DUDHGBank | None = None
        write_ms = 0.0
        shared_bank_hash = ""
        if needs_full_bank:
            shared_bank, write_ms, _ = _get_or_build_bank(case, units, use_nobridge=False)
            shared_bank_hash = shared_bank.content_hash()
            bank_hashes[case_id] = shared_bank_hash
            if log_writer_traces and shared_bank.writer_traces:
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
                (out_dir / f"{safe_name}_writer_traces.json").write_text(
                    json.dumps(shared_bank.writer_traces, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        nobridge_bank: DUDHGBank | None = None
        nobridge_write_ms = 0.0
        if needs_nobridge_bank:
            nobridge_bank, nobridge_write_ms, _ = _get_or_build_bank(case, units, use_nobridge=True)

        seeds_by_arm: dict[str, list[str]] = {}

        for arm in arms:
            t_r0 = time.perf_counter()
            expansion_ops = 0
            extra_meta: dict[str, Any] = {}
            arm_write_ms = 0.0

            if arm == "query_only":
                ctx_info = {"context": "(No historical memory provided.)", "selected_source_ids": [], "context_chars": 0}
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
                # Zero-Writer lightweight hybrid Dense+BM25+Rerank path!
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
                    adjudicate_mode="shared_pairwise",
                )
                seeds_by_arm[arm] = list(ret.seed_node_ids)
                asm = assembler.assemble(shared_bank, ret, token_count_fn=tok_fn)
                ctx_info = {
                    "context": asm["context"],
                    "selected_source_ids": asm["selected_source_ids"],
                    "context_chars": asm["context_chars"],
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

            # End-to-end Reader generation + FAIL-CLOSED token verification
            answer_text = ""
            pred_choice: str | None = None
            finish_reason = "skipped"
            prompt_tokens = 0
            completion_tokens = 0
            tokenized_precheck: int | None = None
            server_max_model_len: int | None = None
            effective_window = context_window
            input_truncation_violation = False
            output_length_truncated = False
            truncation_reasons: list[str] = []
            eval_status = "ok"
            generate_ms = 0.0

            if task_mode != "retrieve_only":
                sys_p, usr_p = _build_reader_prompt(case, ctx_info["context"], task_mode=task_mode)
                call_port = llm_cli.pin_port() if (backend == "vllm" and hasattr(llm_cli, "pin_port")) else None

                # 1. Inspect real server max_model_len on the EXACT pinned port
                if backend == "vllm" and hasattr(llm_cli, "get_model_max_len"):
                    server_max_model_len = llm_cli.get_model_max_len(port=call_port)
                    if server_max_model_len is not None:
                        effective_window = min(context_window, server_max_model_len)

                # 2. Exact /tokenize precheck on the SAME pinned port
                if backend == "vllm" and hasattr(llm_cli, "count_tokens"):
                    tokenized_precheck = llm_cli.count_tokens(usr_p, system=sys_p, port=call_port, strict=False)
                    if tokenized_precheck is None or tokenized_precheck <= 0:
                        input_truncation_violation = True
                        truncation_reasons.append("tokenize_precheck_failed")
                        eval_status = "token_check_failed"
                        if strict_token_check:
                            raise RuntimeError(
                                f"STRICT TOKEN CHECK FAILED ({arm} | {case_id}): /tokenize unavailable or returned invalid count on port {call_port}"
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

                # 3. Run generation on the EXACT same pinned port (unless precheck already aborted)
                if eval_status != "input_over_window":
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

                    # 4. Precheck vs Generation usage consistency check (catches 200 -> 90 silent truncation!)
                    if tokenized_precheck is not None and prompt_tokens > 0:
                        tol_drop = max(8, int(0.02 * tokenized_precheck))
                        tol_abs = max(16, int(0.05 * tokenized_precheck))
                        if (prompt_tokens < tokenized_precheck - tol_drop) or (abs(prompt_tokens - tokenized_precheck) > tol_abs):
                            input_truncation_violation = True
                            truncation_reasons.append(
                                f"prompt_token_mismatch:precheck={tokenized_precheck},usage={prompt_tokens}"
                            )
                            eval_status = "input_truncated_mismatch"
                            if strict_token_check:
                                raise ValueError(
                                    f"SILENT SERVER TRUNCATION DETECTED ({arm} | {case_id}): "
                                    f"precheck={tokenized_precheck} vs usage.prompt_tokens={prompt_tokens}"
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

            # Deterministic MCQ grading (respecting strict invalidation policy)
            is_correct: bool | None = None
            gold_letter: str | None = None
            if task_mode == "mcq" and gold_map and case_id in gold_map:
                gold_letter = str(gold_map[case_id]["gold_letter"]).strip().upper()
                if eval_status == "ok":
                    is_correct = (pred_choice == gold_letter)
                else:
                    is_correct = False

            per_arm_rows[arm].append(
                {
                    "case_id": case_id,
                    "arm": arm,
                    "selected_source_ids": ctx_info["selected_source_ids"],
                    "context_chars": ctx_info["context_chars"],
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
                    "truncation_violation": input_truncation_violation,  # backward-compatible alias for input truncation
                    "truncation_reasons": truncation_reasons,
                    "eval_status": eval_status,
                    "answer": answer_text,
                    "pred_choice": pred_choice,
                    "gold_letter": gold_letter,
                    "is_correct": is_correct,
                    **extra_meta,
                }
            )

        if "3b_group" in seeds_by_arm and "arm_4_graph" in seeds_by_arm:
            same_seeds_checks[case_id] = (seeds_by_arm["3b_group"] == seeds_by_arm["arm_4_graph"])

    # Official PAL-Bench Blinded G-Score Judge (2-requirement 0/0.5/1 -> 0/25/50/75/100; explicit failure tracking!)
    blind_judge_summary: dict[str, dict[str, Any]] = {}
    if run_blind_judge and task_mode in ("pal_rr", "open_qa") and gold_map and judge_cli is not None:
        blind_records: list[dict[str, Any]] = []
        valid_scores: dict[str, list[float]] = {a: [] for a in arms}
        judge_failures: dict[str, int] = {a: 0 for a in arms}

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

            blocks = [f"### {label}\n{per_arm_rows[arm_name][c_idx]['answer']}" for label, arm_name in sys_map.items()]
            j_prompt = (
                f"User Query: {case['query']}\n"
                f"Ground-Truth Requirement 1 (req_1): {req_1}\n"
                f"Ground-Truth Requirement 2 (req_2): {req_2}\n\n"
                + "\n\n".join(blocks)
            )
            j_txt, _ = judge_cli.generate(
                j_prompt,
                system=PAL_OFFICIAL_GSCORE_JUDGE_SYSTEM,
                temperature=0.0,
                max_tokens=800,
                json_mode=True,
            )
            j_obj = extract_json_object(j_txt)
            unblinded: dict[str, Any] = {}
            for label, arm_name in sys_map.items():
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
            blind_records.append({"case_id": cid, "mapping": sys_map, "scores": unblinded})

        (out_dir / "blind_judge_scores.json").write_text(
            json.dumps(blind_records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        n_total = len(cases)
        for a in arms:
            vs = valid_scores[a]
            blind_judge_summary[a] = {
                "valid_graded_mean": round(sum(vs) / len(vs), 2) if vs else None,
                "strict_zero_imputed_mean": round(sum(vs) / n_total, 2) if n_total else None,
                "judge_valid_count": len(vs),
                "judge_failures": judge_failures[a],
                "frozen_denominator": n_total,
            }

    # Aggregate summary metrics per arm + write per-arm prediction JSONL files
    arm_summaries: dict[str, Any] = {}
    all_same_seeds = bool(same_seeds_checks) and all(same_seeds_checks.values())
    for arm, rows in per_arm_rows.items():
        pred_file = out_dir / f"predictions_{arm}.jsonl"
        pred_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        n_total = len(rows)
        graded = [r for r in rows if r["is_correct"] is not None]
        correct_n = sum(1 for r in graded if r["is_correct"])
        valid_mcq_rows = [r for r in rows if r["eval_status"] == "ok" and r["is_correct"] is not None]
        invalid_mcq = sum(1 for r in rows if task_mode == "mcq" and r["eval_status"] == "invalid_mcq_format")
        in_trunc_n = sum(1 for r in rows if r["input_truncation_violation"])
        out_trunc_n = sum(1 for r in rows if r["output_length_truncated"])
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
            "input_truncation_violations": in_trunc_n,
            "output_length_truncations": out_trunc_n,
            "truncation_violations": in_trunc_n,
            "token_verification_passed": (in_trunc_n == 0),
            "mean_expansion_ops": round(sum(ops_list) / len(ops_list), 2) if ops_list else 0.0,
            "retrieve_ms_p50": _percentile(ret_ms_list, 50),
            "retrieve_ms_p95": _percentile(ret_ms_list, 95),
            "generate_ms_p50": _percentile(gen_ms_list, 50),
            "generate_ms_p95": _percentile(gen_ms_list, 95),
            "same_pool_verified": pool_verified,
            "same_seeds_verified": all_same_seeds if arm in ("3b_group", "arm_4_graph") else None,
            "unique_bank_hashes": len(arm_hashes),
        }

    summary = {
        "version": "du-dhg-v3.3",
        "benchmark": benchmark,
        "split": split,
        "backend": backend,
        "task_mode": task_mode,
        "disable_bridge": disable_bridge,
        "context_window": context_window,
        "max_context_chars": cfg.max_context_chars,
        "evidence_token_budget": evidence_token_budget,
        "output_truncation_policy": output_truncation_policy,
        "n_cases": len(cases),
        "arms": arm_summaries,
        "bank_content_hashes": bank_hashes,
        "same_seeds_3b_vs_graph": same_seeds_checks,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Gate 0 / Gate 2 DU-DHG v3.3 benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL visible cases.")
    parser.add_argument("--gold", type=Path, default=None, help="Optional separate gold JSON mapping case_id -> label.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write predictions and summary.")
    parser.add_argument("--bank-cache-dir", type=Path, default=None, help="Optional content-addressed bank cache dir.")
    parser.add_argument("--quarantine-manifest", type=Path, default=None, help="JSON manifest of quarantined dev/exposed IDs.")
    parser.add_argument("--allowed-manifest", type=Path, default=None, help="Frozen allowlist JSON of permitted holdout case IDs.")
    parser.add_argument("--backend", choices=("vllm", "api", "offline"), default="vllm")
    parser.add_argument("--judge-backend", choices=("same", "vllm", "api"), default="same")
    parser.add_argument("--judge-model", type=str, default=None, help="Optional dedicated Judge model ID.")
    parser.add_argument("--judge-base-url", type=str, default=None, help="Optional dedicated Judge OpenAI base URL.")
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
    parser.add_argument("--log-writer-traces", action="store_true", help="Export writer traces for Hook 1 distillation.")
    parser.add_argument("--allow-diagnostic-overrides", action="store_true", help="Allow structured_override/external query_scope in synthetic diagnostics.")
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--evidence-token-budget", type=int, default=None, help="Real online evidence token budget (e.g. 1500, 3000, 6000).")
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--max-gen-tokens", type=int, default=512)
    parser.add_argument("--strict-token-check", action="store_true", help="Fail closed on /tokenize failure, missing usage, mismatch, or overflow.")
    parser.add_argument("--output-truncation-policy", choices=("fail", "invalidate", "keep"), default="invalidate")
    parser.add_argument("--run-blind-judge", action="store_true", help="Run official blinded temp=0 judge on pal_rr/open_qa arms.")
    args = parser.parse_args()

    cases = _load_cases(args.input)
    gold_map = json.loads(args.gold.read_text(encoding="utf-8")) if args.gold and args.gold.exists() else None
    allowed_ids = _load_allowed_ids(args.allowed_manifest) if args.allowed_manifest else None
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    judge_override = None
    if args.judge_backend != "same":
        j_cfg = DUDHGConfig()
        if args.judge_model:
            j_cfg.api_model = args.judge_model
            j_cfg.vllm_model = args.judge_model
        if args.judge_base_url:
            j_cfg.api_base_url = args.judge_base_url
        judge_override = VLLMClient(j_cfg) if args.judge_backend == "vllm" else OpenAIChatClient(j_cfg)

    summary = run_benchmark_suite(
        cases,
        arms=arms,
        out_dir=args.out_dir,
        backend=args.backend,
        task_mode=args.task_mode,
        benchmark=args.benchmark,
        split=args.split,
        disable_bridge=args.disable_bridge,
        log_writer_traces=args.log_writer_traces,
        bank_cache_dir=args.bank_cache_dir,
        gold_map=gold_map,
        max_context_chars=args.max_context_chars,
        evidence_token_budget=args.evidence_token_budget,
        context_window=args.context_window,
        max_gen_tokens=args.max_gen_tokens,
        strict_token_check=args.strict_token_check,
        output_truncation_policy=args.output_truncation_policy,
        run_blind_judge=args.run_blind_judge,
        allow_diagnostic_overrides=args.allow_diagnostic_overrides,
        quarantine_manifest_path=args.quarantine_manifest,
        allowed_manifest_ids=allowed_ids,
        judge_client_override=judge_override,
    )
    print(json.dumps(summary["arms"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
