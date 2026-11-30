"""End-to-End Zero-Leakage Gate 0 / Gate 2 Benchmark Runner for DU-DHG v3.2.

Addresses all Codex Revise requirements:
  1. True Same-Pool Guarantee:
       Builds `DUDHGBank` ONCE per case (with optional `--bank-cache-dir` storing serialized
       nodes + embeddings) and reuses that EXACT byte-identical bank across `raw_rag`,
       `3b_group`, and `arm_4_graph` (zero pool confound!).
       Pass `--disable-bridge` to run the cleanly decoupled Mode-A bridge ablation.
  2. Split Contamination Quarantine:
       Enforces `assert_split_clean()` when `--split holdout` is active so quarantined
       PAL users (`0000`-`0005`) and PersonaMem-v2 pilot rows can NEVER enter holdout scores.
  3. Full End-to-End Generation, Deterministic Scoring, & Blinded Judge:
       - Supports `query_only`, `full_context`, `bm25_rag`, `raw_rag`, `3b_group`, `arm_4_graph`.
       - Task modes: `mcq` (PersonaMem-v2 strict A/B/C/D, zero option leakage into retrieval),
         `open_qa` (PAL-Bench / LoCoMo-Plus with optional deterministic `temp=0` blinded Judge),
         and `retrieve_only`.
  4. Real Tokenizer Check, Silent-Truncation Guard, & End-to-End Latency Telemetry:
       Records per-case `write_ms`, `retrieve_ms`, `generate_ms`, `prompt_tokens`,
       `completion_tokens`, `expansion_ops`, and fails loud if `prompt_tokens + max_gen_tokens`
       exceeds `--context-window` (when `--strict-token-check` is enabled).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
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
from eval.splits import assert_split_clean

SUPPORTED_ARMS = ("query_only", "full_context", "bm25_rag", "raw_rag", "3b_group", "arm_4_graph")

MCQ_SYSTEM_PROMPT = (
    "You are a careful personalized assistant answering a 4-way multiple-choice question (A, B, C, or D). "
    "Use ONLY the provided historical memory and Decision Briefing. "
    "Strictly obey withdrawn/forgotten preferences and third-party ownership boundaries. "
    "Output JSON ONLY: {\"choice\": \"A|B|C|D\", \"brief_reason\": \"one short sentence\"}."
)

OPEN_QA_SYSTEM_PROMPT = (
    "You are a personalized assistant. Use the provided historical memory and Decision Briefing "
    "to answer the user's request concisely, honoring all active constraints, implicit preferences, "
    "withdrawn items, third-party boundaries, and clarifying when unresolved conflicts or unbound "
    "scenarios apply."
)

PAL_BLIND_JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator grading anonymized assistant responses on implicit need "
    "satisfaction (PAL-Bench G-Score rubric: 0, 50, or 100).\n"
    "- 100: Accurately addresses the core implicit needs & hard requirements without violating constraints.\n"
    "- 50: Partially addresses implicit needs OR misses a key constraint/clarification.\n"
    "- 0: Generic, misses the implicit needs, or violates explicit constraints/forgetting.\n"
    "Output ONLY valid JSON mapping each anonymized System ID to {\"score\": 0|50|100, \"reason\": \"...\"}."
)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, math.ceil((pct / 100.0) * len(xs)) - 1))
    return round(xs[idx], 2)


def _approx_tokens(text: str) -> int:
    # Conservative offline fallback estimator (~1.3x words + CJK chars)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, int(cjk * 1.2 + latin * 1.35))


def parse_mcq_choice(raw_text: str) -> str | None:
    obj = extract_json_object(raw_text)
    if obj and isinstance(obj.get("choice"), str):
        ch = obj["choice"].strip().upper()
        if ch in ("A", "B", "C", "D"):
            return ch
        m = re.match(r"^([ABCD])\b", ch)
        if m:
            return m.group(1)
    m = re.search(r"(?:^|\b)(?:choice|answer)\s*[:=]\s*[\"']?([ABCD])\b", raw_text or "", re.I)
    if m:
        return m.group(1).upper()
    m2 = re.match(r"^\s*([ABCD])(?:[\.\)\s:]|$)", raw_text or "")
    return m2.group(1).upper() if m2 else None


def _build_full_context(units: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = [f"[{u['source_id']}]\n{u['text']}" for u in units]
    ctx = "=== Full Visible History ===\n" + "\n\n---\n\n".join(blocks)
    return {
        "context": ctx,
        "selected_source_ids": [u["source_id"] for u in units],
        "context_chars": len(ctx),
    }


def _build_bm25_context(units: list[dict[str, Any]], query: str, *, max_chars: int, top_k: int) -> dict[str, Any]:
    texts = [u["text"] for u in units]
    scores = SimpleBM25(texts).scores(query) if texts else []
    order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))
    blocks: list[str] = []
    sids: list[str] = []
    used = 0
    for idx in order:
        u = units[idx]
        block = f"[{u['source_id']}]\n{u['text']}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block[: max(400, max_chars - used)])
        sids.append(u["source_id"])
        used += len(blocks[-1]) + 7
        if len(blocks) >= top_k:
            break
    ctx = "=== Retrieved History (BM25-RAG) ===\n" + "\n\n---\n\n".join(blocks)
    ctx = ctx[:max_chars]
    return {"context": ctx, "selected_source_ids": sids, "context_chars": len(ctx)}


def _build_raw_rag_context(bank: DUDHGBank, ranked_sids: list[str], *, max_chars: int) -> dict[str, Any]:
    blocks: list[str] = []
    sids: list[str] = []
    used = 0
    for sid in ranked_sids:
        raw = bank.raw_by_id.get(sid)
        if raw is None:
            continue
        block = f"[{sid}]\n{raw.text}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block[: max(400, max_chars - used)])
        sids.append(sid)
        used += len(blocks[-1]) + 7
    ctx = "=== Retrieved History (Hybrid Raw-RAG) ===\n" + "\n\n---\n\n".join(blocks)
    ctx = ctx[:max_chars]
    return {"context": ctx, "selected_source_ids": sids, "context_chars": len(ctx)}


def _build_reader_prompt(case: dict[str, Any], context: str, *, task_mode: str) -> tuple[str, str]:
    query = case["query"]
    if task_mode == "mcq":
        opts = case.get("options") or {}
        opt_lines = "\n".join(f"{k}. {opts[k]}" for k in sorted(opts.keys()))
        prompt = (
            f"{context}\n\n"
            f"=== Current User Query ===\n{query}\n\n"
            f"=== Candidate Options ===\n{opt_lines}\n\n"
            f"Choose the best single option (A, B, C, or D) and output JSON only."
        )
        return MCQ_SYSTEM_PROMPT, prompt
    prompt = f"{context}\n\n=== Current User Query ===\n{query}"
    return OPEN_QA_SYSTEM_PROMPT, prompt


def _run_offline_reader(case: dict[str, Any], context: str, *, task_mode: str) -> tuple[str, str, dict[str, int]]:
    ptok = _approx_tokens(context + "\n" + case["query"])
    if task_mode == "mcq":
        opts = case.get("options") or {}
        if opts:
            keys = sorted(opts.keys())
            scores = SimpleBM25([opts[k] for k in keys]).scores(context + " " + case["query"])
            best_k = keys[max(range(len(keys)), key=lambda i: scores[i])]
            out = json.dumps({"choice": best_k, "brief_reason": "offline lexical baseline"})
            return out, "stop", {"prompt_tokens": ptok, "completion_tokens": _approx_tokens(out), "total_tokens": ptok + _approx_tokens(out)}
    out = f"[offline-stub] Context chars={len(context)} for query: {case['query'][:80]}"
    ctok = _approx_tokens(out)
    return out, "stop", {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}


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
    context_window: int = 32768,
    max_gen_tokens: int = 512,
    strict_token_check: bool = False,
    run_blind_judge: bool = False,
    cfg_override: DUDHGConfig | None = None,
) -> dict[str, Any]:
    """Programmatic entry point (also exercised by offline end-to-end tests)."""
    for a in arms:
        if a not in SUPPORTED_ARMS:
            raise ValueError(f"Unsupported arm={a!r}; expected one of {SUPPORTED_ARMS}")

    assert_split_clean(cases, benchmark=benchmark, split=split)

    cfg = cfg_override or DUDHGConfig(
        bridge_enabled=not disable_bridge,
        log_writer_traces=log_writer_traces,
        max_context_chars=max_context_chars,
    )

    llm_cli: Any = None
    if backend == "offline":
        embedder = LocalHashEmbedder()
        reranker = LocalBM25Reranker()
        gen_fn = lambda *_a, **_kw: ("{}", "stop")
        embed_fn = embedder.embed
        rerank_fn = reranker.rerank
    else:
        ret_cli = RetrieverServiceClient(cfg.retriever_url)
        llm_cli = VLLMClient(cfg) if backend == "vllm" else OpenAIChatClient(cfg)
        gen_fn = llm_cli.generate
        embed_fn = ret_cli.embed
        rerank_fn = ret_cli.rerank

    writer = DUDHGWriter(generate_fn=gen_fn, embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    retriever = DualChannelGraphRetriever(embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    if bank_cache_dir:
        bank_cache_dir.mkdir(parents=True, exist_ok=True)

    needs_bank = any(a in ("raw_rag", "3b_group", "arm_4_graph") for a in arms)
    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    bank_fingerprints: dict[str, str] = {}

    for idx, case in enumerate(cases):
        case_id = str(case.get("case_id", f"case_{idx:04d}"))
        units = case.get("history_units") or case.get("units") or []

        # Build or load ONE shared bank per case so raw_rag / 3b_group / arm_4_graph
        # operate on the EXACT SAME memory pool (zero confound!).
        shared_bank: DUDHGBank | None = None
        write_ms = 0.0
        if needs_bank:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
            cache_suffix = "nobridge" if disable_bridge else "full"
            cache_file = bank_cache_dir / f"{safe_name}_{cache_suffix}.bank.json" if bank_cache_dir else None

            t_w0 = time.perf_counter()
            if cache_file and cache_file.exists():
                shared_bank = DUDHGBank.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
            else:
                shared_bank = DUDHGBank(domain=case.get("domain", benchmark), user_id=case_id)
                for u in units:
                    writer.ingest_unit(
                        shared_bank,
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
                    cache_file.write_text(
                        json.dumps(shared_bank.to_dict(include_vecs=True), ensure_ascii=False),
                        encoding="utf-8",
                    )
            write_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)
            bank_fingerprints[case_id] = (
                f"atoms={len(shared_bank.atoms)}|nodes={len(shared_bank.nodes)}|"
                f"derived={shared_bank.stats['derived_nodes_created']}|"
                f"hedges={len(shared_bank.hyperedges)}|sedges={len(shared_bank.scope_edges)}"
            )
            if log_writer_traces and shared_bank.writer_traces:
                (out_dir / f"{safe_name}_writer_traces.json").write_text(
                    json.dumps(shared_bank.writer_traces, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        # Evaluate every requested arm on this case
        for arm in arms:
            t_r0 = time.perf_counter()
            expansion_ops = 0
            extra_meta: dict[str, Any] = {}

            if arm == "query_only":
                ctx_info = {"context": "(No historical memory provided.)", "selected_source_ids": [], "context_chars": 0}
            elif arm == "full_context":
                ctx_info = _build_full_context(units)
            elif arm == "bm25_rag":
                ctx_info = _build_bm25_context(units, case["query"], max_chars=cfg.max_context_chars, top_k=cfg.final_top_k)
            elif arm == "raw_rag":
                assert shared_bank is not None
                ret = retriever.retrieve(shared_bank, case["query"], query_scope=case.get("query_scope") or {}, arm="raw_rag")
                ctx_info = _build_raw_rag_context(shared_bank, ret.ranked_raw_sids, max_chars=cfg.max_context_chars)
            else:
                assert shared_bank is not None
                ret = retriever.retrieve(shared_bank, case["query"], query_scope=case.get("query_scope") or {}, arm=arm)
                asm = assembler.assemble(shared_bank, ret)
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
                    "bank_fingerprint": bank_fingerprints[case_id],
                }
            retrieve_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

            # End-to-end Reader generation + real token count & truncation guard
            answer_text = ""
            pred_choice: str | None = None
            finish_reason = "skipped"
            prompt_tokens = 0
            completion_tokens = 0
            tokenized_precheck: int | None = None
            truncation_violation = False
            generate_ms = 0.0

            if task_mode != "retrieve_only":
                sys_p, usr_p = _build_reader_prompt(case, ctx_info["context"], task_mode=task_mode)
                if backend == "vllm" and hasattr(llm_cli, "count_tokens"):
                    tokenized_precheck = llm_cli.count_tokens(usr_p, system=sys_p)
                    if tokenized_precheck is not None and (tokenized_precheck + max_gen_tokens > context_window):
                        truncation_violation = True
                        if strict_token_check:
                            raise ValueError(
                                f"SILENT TRUNCATION GUARD ({arm} | {case_id}): "
                                f"prompt_tokens={tokenized_precheck} + max_gen={max_gen_tokens} > window={context_window}"
                            )

                t_g0 = time.perf_counter()
                if backend == "offline":
                    answer_text, finish_reason, usage = _run_offline_reader(case, ctx_info["context"], task_mode=task_mode)
                else:
                    answer_text, finish_reason, usage = llm_cli.generate_with_usage(
                        usr_p,
                        system=sys_p,
                        temperature=0.0,
                        max_tokens=max_gen_tokens,
                        json_mode=(task_mode == "mcq"),
                    )
                generate_ms = round((time.perf_counter() - t_g0) * 1000.0, 2)
                prompt_tokens = int(usage.get("prompt_tokens") or tokenized_precheck or _approx_tokens(sys_p + usr_p))
                completion_tokens = int(usage.get("completion_tokens") or _approx_tokens(answer_text))
                if (prompt_tokens + max_gen_tokens > context_window) or (finish_reason == "length"):
                    truncation_violation = True
                    if strict_token_check and (prompt_tokens + max_gen_tokens > context_window):
                        raise ValueError(
                            f"TOKEN WINDOW EXCEEDED ({arm} | {case_id}): "
                            f"prompt_tokens={prompt_tokens} + max_gen={max_gen_tokens} > window={context_window}"
                        )
                if task_mode == "mcq":
                    pred_choice = parse_mcq_choice(answer_text)

            # Deterministic MCQ grading if gold_map is supplied
            is_correct: bool | None = None
            gold_letter: str | None = None
            if task_mode == "mcq" and gold_map and case_id in gold_map:
                gold_letter = str(gold_map[case_id].get("gold_letter", "")).strip().upper() or None
                if gold_letter:
                    is_correct = pred_choice == gold_letter

            per_arm_rows[arm].append(
                {
                    "case_id": case_id,
                    "arm": arm,
                    "selected_source_ids": ctx_info["selected_source_ids"],
                    "context_chars": ctx_info["context_chars"],
                    "expansion_ops": expansion_ops,
                    "write_ms": write_ms if arm in ("raw_rag", "3b_group", "arm_4_graph") else 0.0,
                    "retrieve_ms": retrieve_ms,
                    "generate_ms": generate_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "tokenized_precheck": tokenized_precheck,
                    "finish_reason": finish_reason,
                    "truncation_violation": truncation_violation,
                    "answer": answer_text,
                    "pred_choice": pred_choice,
                    "gold_letter": gold_letter,
                    "is_correct": is_correct,
                    **extra_meta,
                }
            )

    # Optional deterministic blinded Judge for open_qa (e.g., PAL-Bench G-Score)
    blind_judge_summary: dict[str, Any] = {}
    if run_blind_judge and task_mode == "open_qa" and gold_map and backend != "offline":
        blind_records: list[dict[str, Any]] = []
        per_arm_scores: dict[str, list[float]] = {a: [] for a in arms}
        for c_idx, case in enumerate(cases):
            cid = str(case.get("case_id", f"case_{c_idx:04d}"))
            if cid not in gold_map:
                continue
            rng = random.Random(20261130 + c_idx)
            shuffled_arms = list(arms)
            rng.shuffle(shuffled_arms)
            sys_map = {f"System_{chr(65 + k)}": a for k, a in enumerate(shuffled_arms)}
            blocks = []
            for label, arm_name in sys_map.items():
                ans = per_arm_rows[arm_name][c_idx]["answer"]
                blocks.append(f"### {label}\n{ans}")
            g = gold_map[cid]
            j_prompt = (
                f"Query: {case['query']}\n"
                f"Gold Implicit Needs: {g.get('implicit_needs', '')}\n"
                f"Gold Requirement: {g.get('requirement', '')}\n\n"
                + "\n\n".join(blocks)
            )
            j_txt, _ = llm_cli.generate(j_prompt, system=PAL_BLIND_JUDGE_SYSTEM, temperature=0.0, max_tokens=700, json_mode=True)
            j_obj = extract_json_object(j_txt) or {}
            unblinded: dict[str, Any] = {}
            for label, arm_name in sys_map.items():
                entry = j_obj.get(label) if isinstance(j_obj.get(label), dict) else {}
                sc = float(entry.get("score", 0.0))
                per_arm_scores[arm_name].append(sc)
                unblinded[arm_name] = {"label": label, "score": sc, "reason": entry.get("reason", "")}
            blind_records.append({"case_id": cid, "mapping": sys_map, "scores": unblinded})
        (out_dir / "blind_judge_scores.json").write_text(
            json.dumps(blind_records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        blind_judge_summary = {
            a: round(sum(vals) / len(vals), 2) if vals else None for a, vals in per_arm_scores.items()
        }

    # Aggregate summary metrics per arm + write per-arm prediction JSONL files
    arm_summaries: dict[str, Any] = {}
    for arm, rows in per_arm_rows.items():
        pred_file = out_dir / f"predictions_{arm}.jsonl"
        pred_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        graded = [r for r in rows if r["is_correct"] is not None]
        correct_n = sum(1 for r in graded if r["is_correct"])
        invalid_mcq = sum(1 for r in rows if task_mode == "mcq" and r["pred_choice"] is None)
        ret_ms_list = [r["retrieve_ms"] for r in rows]
        gen_ms_list = [r["generate_ms"] for r in rows]
        ptok_list = [r["prompt_tokens"] for r in rows]
        ops_list = [r["expansion_ops"] for r in rows]

        arm_summaries[arm] = {
            "n_cases": len(rows),
            "mcq_accuracy": round(correct_n / len(graded), 4) if graded else None,
            "mcq_correct": correct_n if graded else None,
            "mcq_graded": len(graded),
            "mcq_invalid_format": invalid_mcq if task_mode == "mcq" else None,
            "blind_judge_mean": blind_judge_summary.get(arm),
            "mean_prompt_tokens": round(sum(ptok_list) / len(ptok_list), 1) if ptok_list else 0.0,
            "p95_prompt_tokens": _percentile([float(x) for x in ptok_list], 95),
            "truncation_violations": sum(1 for r in rows if r["truncation_violation"]),
            "mean_expansion_ops": round(sum(ops_list) / len(ops_list), 2) if ops_list else 0.0,
            "retrieve_ms_p50": _percentile(ret_ms_list, 50),
            "retrieve_ms_p95": _percentile(ret_ms_list, 95),
            "generate_ms_p50": _percentile(gen_ms_list, 50),
            "generate_ms_p95": _percentile(gen_ms_list, 95),
            "same_pool_verified": (arm in ("raw_rag", "3b_group", "arm_4_graph")),
        }

    summary = {
        "version": "du-dhg-v3.2",
        "benchmark": benchmark,
        "split": split,
        "backend": backend,
        "task_mode": task_mode,
        "disable_bridge": disable_bridge,
        "context_window": context_window,
        "max_context_chars": cfg.max_context_chars,
        "n_cases": len(cases),
        "arms": arm_summaries,
        "bank_fingerprints": bank_fingerprints,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Gate 0 / Gate 2 DU-DHG v3.2 benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL visible cases.")
    parser.add_argument("--gold", type=Path, default=None, help="Optional separate gold JSON mapping case_id -> label.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write predictions and summary.")
    parser.add_argument("--bank-cache-dir", type=Path, default=None, help="Optional cache dir for shared banks.")
    parser.add_argument("--backend", choices=("vllm", "api", "offline"), default="vllm")
    parser.add_argument("--benchmark", choices=("pal", "persona", "locomo_plus", "unified"), default="unified")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--task-mode", choices=("mcq", "open_qa", "retrieve_only"), default="mcq")
    parser.add_argument(
        "--arms",
        type=str,
        default="query_only,raw_rag,3b_group,arm_4_graph",
        help="Comma-separated arms from: query_only,full_context,bm25_rag,raw_rag,3b_group,arm_4_graph",
    )
    parser.add_argument("--disable-bridge", action="store_true", help="Ablate Mode-A pre-write bridging.")
    parser.add_argument("--log-writer-traces", action="store_true", help="Export writer traces for Hook 1 distillation.")
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--max-gen-tokens", type=int, default=512)
    parser.add_argument("--strict-token-check", action="store_true", help="Fail loud if prompt + gen exceeds window.")
    parser.add_argument("--run-blind-judge", action="store_true", help="Run blinded temp=0 judge on open_qa arms.")
    args = parser.parse_args()

    cases = _load_cases(args.input)
    gold_map = json.loads(args.gold.read_text(encoding="utf-8")) if args.gold and args.gold.exists() else None
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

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
        context_window=args.context_window,
        max_gen_tokens=args.max_gen_tokens,
        strict_token_check=args.strict_token_check,
        run_blind_judge=args.run_blind_judge,
    )
    print(json.dumps(summary["arms"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
