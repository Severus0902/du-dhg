"""Unified zero-leakage benchmark runner for PersonaMem-v2 / PAL-Bench / LoCoMo-Plus.

Supports paired same-pool comparisons across:
  - `--arm raw_rag`
  - `--arm 3b_group` (strong non-graph flat multi-key grouping baseline)
  - `--arm arm_4_graph` (typed 1-hop scope graph expansion + conflict/branch protection)

And pluggable LLM backends:
  - `--backend vllm` (local Qwen3-8B / Qwen2.5-7B-Instruct with locked `enable_thinking=False`)
  - `--backend api` (strong teacher model via OpenAI-compatible API)
  - `--backend offline` (deterministic local hash/BM25 smoke test)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from du_dhg import (
    DUDHGWriter,
    DUDHGBank,
    DUDHGConfig,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    OpenAIChatClient,
    RawUnit,
    RetrieverServiceClient,
    DecisionBriefingAssembler,
    VLLMClient,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run du-dhg Training-Free benchmark & ablation.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL cases (history_units, query, query_scope?).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write banks, briefings, and summary.")
    parser.add_argument("--backend", choices=("vllm", "api", "offline"), default="vllm")
    parser.add_argument("--arm", choices=("raw_rag", "3b_group", "arm_4_graph"), default="arm_4_graph")
    parser.add_argument("--disable-bridge", action="store_true", help="Disable Mode-A pre-write bridging (ablation).")
    parser.add_argument("--log-writer-traces", action="store_true", help="Export writer traces for Hook 1 distillation.")
    args = parser.parse_args()

    cfg = DUDHGConfig(
        bridge_enabled=not args.disable_bridge,
        log_writer_traces=args.log_writer_traces,
    )
    if args.backend == "offline":
        embedder = LocalHashEmbedder()
        reranker = LocalBM25Reranker()
        gen_fn = lambda *_a, **_kw: ("{}", "stop")
        embed_fn = embedder.embed
        rerank_fn = reranker.rerank
    else:
        ret_cli = RetrieverServiceClient(cfg.retriever_url)
        llm_cli = VLLMClient(cfg) if args.backend == "vllm" else OpenAIChatClient(cfg)
        gen_fn = llm_cli.generate
        embed_fn = ret_cli.embed
        rerank_fn = ret_cli.rerank

    writer = DUDHGWriter(generate_fn=gen_fn, embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    retriever = DualChannelGraphRetriever(embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_jsonl(args.input)
    results: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        case_id = str(case.get("case_id", f"case_{idx:04d}"))
        bank = DUDHGBank(domain=case.get("domain", "unified"), user_id=case_id)
        for u in case.get("history_units", []):
            writer.ingest_unit(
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

        ret = retriever.retrieve(
            bank,
            case["query"],
            query_scope=case.get("query_scope") or {},
            arm=args.arm,
        )
        assembled = assembler.assemble(bank, ret)
        results.append(
            {
                "case_id": case_id,
                "arm": args.arm,
                "selected_source_ids": assembled["selected_source_ids"],
                "active_hard_ids": assembled["active_hard_ids"],
                "active_soft_ids": assembled["active_soft_ids"],
                "branch_ids": assembled["branch_ids"],
                "conflict_pairs": assembled["conflict_pairs"],
                "needs_clarification": assembled["needs_clarification"],
                "expansion_ops": ret.expansion_ops,
                "context_chars": assembled["context_chars"],
                "bank_stats": bank.stats,
            }
        )
        if args.log_writer_traces and bank.writer_traces:
            (args.out_dir / f"{case_id}_writer_traces.json").write_text(
                json.dumps(bank.writer_traces, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(
        json.dumps({"arm": args.arm, "n_cases": len(results), "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Completed {len(results)} cases under arm={args.arm}. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
