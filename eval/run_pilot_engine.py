"""Ingest parallel Writer subagent JSON outputs through the REAL `du_dhg` Python engine
and build strictly same-budget, zero-leakage Reader prompt packs for paired comparison:
  - Arm 0: query_only (zero history floor)
  - Arm 1: bm25_rag (pure bilingual Okapi BM25 top-K raw history, same budget)
  - Arm 2: 3b_group (DU-DHG atoms + AND/OR maintenance + flat multi-key grouping + Decision Briefing)
  - Arm 3: arm_4_graph (DU-DHG full: Mode-A derived hyperedges + 5-way Scope Graph + 1-hop typed expansion + Decision Briefing)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from du_dhg import (
    ConditionalNode,
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    DecisionBriefingAssembler,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    SimpleBM25,
    SupportHyperedge,
    evaluate_hyperedge,
    recompute_node,
)
from du_dhg.schema import canonicalize_slot, normalize_key

BASE_DIR = Path("/Users/weixirun/Downloads/memory/du-dhg")
DATA_DIR = BASE_DIR / "pilot_data"
OUT_DIR = BASE_DIR / "pilot_outputs"

MAX_ONLINE_CHARS = 5500  # Strict identical online context budget across all retrieval arms


def _build_bank_from_writer_json(
    case: dict[str, Any],
    writer_obj: dict[str, Any],
    *,
    domain: str,
    include_derived_bridges: bool,
) -> DUDHGBank:
    cfg = DUDHGConfig(
        bridge_enabled=False,  # Derived bridges come from the subagent's offline Mode-A verifier output
        seed_top_k=6,
        expansion_budget=8,
        conflict_reserved_budget=3,
        final_top_k=8,
        max_context_chars=MAX_ONLINE_CHARS,
    )
    embedder = LocalHashEmbedder()
    reranker = LocalBM25Reranker()
    writer = DUDHGWriter(
        generate_fn=lambda *_a, **_kw: ("{}", "stop"),
        embed_fn=embedder.embed,
        rerank_fn=reranker.rerank,
        cfg=cfg,
    )
    bank = DUDHGBank(domain=domain, user_id=case["case_id"])
    speaker_name = str(writer_obj.get("speaker_name") or "user")

    ext_by_sid: dict[str, dict[str, Any]] = {}
    for item in writer_obj.get("units_extractions") or []:
        if isinstance(item, dict) and item.get("source_id"):
            ext_by_sid[str(item["source_id"]).strip()] = item

    # 1. Causally ingest every L0 unit in chronological order through the real DUDHGWriter
    for u in case["units"]:
        sid = u["source_id"]
        ext = ext_by_sid.get(sid)
        if ext is None:
            override: dict[str, Any] = {"interaction_type": "general_qa", "atoms": [], "state_edges": []}
        else:
            norm_atoms: list[dict[str, Any]] = []
            for a in ext.get("atoms") or []:
                if not isinstance(a, dict):
                    continue
                ac = dict(a)
                if not ac.get("proposition") and ac.get("statement"):
                    ac["proposition"] = ac["statement"]
                if not ac.get("rule_kind") and ac.get("category"):
                    ac["rule_kind"] = ac["category"]
                if ext.get("is_withdrawal") and "is_withdrawal" not in ac:
                    ac["is_withdrawal"] = True
                if ext.get("forbidden_scope") and not ac.get("forbidden_scope"):
                    ac["forbidden_scope"] = ext["forbidden_scope"]
                norm_atoms.append(ac)

            raw_edges = list(ext.get("state_edges") or [])
            if not raw_edges and ext.get("relation") and ext.get("target_unit_ids"):
                for tuid in ext.get("target_unit_ids") or []:
                    raw_edges.append(
                        {
                            "relation": ext["relation"],
                            "target_source_id": str(tuid),
                            "reason": ext.get("forbidden_scope", ""),
                        }
                    )

            mapped_edges: list[dict[str, Any]] = []
            for ed in raw_edges:
                if not isinstance(ed, dict):
                    continue
                ed_copy = dict(ed)
                tsid = str(ed_copy.get("target_source_id") or "").strip()
                tslot = normalize_key(str(ed_copy.get("target_slot") or ""))
                if tsid and not ed_copy.get("target_atom_id") and tslot:
                    for aid in bank.atoms_by_source.get(tsid, []):
                        if normalize_key(bank.atoms[aid].slot) == tslot and bank.atoms[aid].status == "active":
                            ed_copy["target_atom_id"] = aid
                            break
                mapped_edges.append(ed_copy)
            itype = ext.get("interaction_type") or ext.get("task_type") or (
                "withdrawal_request" if ext.get("is_withdrawal") else "user_self_sharing"
            )
            override = {
                "interaction_type": itype,
                "atoms": norm_atoms,
                "state_edges": mapped_edges,
                "bypass_rerank_gate": True,  # Edge verified by offline Writer subagent
            }

        writer.ingest_unit(
            bank,
            RawUnit(
                source_id=sid,
                text=u["text"],
                timestamp=u.get("timestamp", ""),
                session_id=u.get("session_id", ""),
                unit_type=u.get("unit_type", "dialogue"),
            ),
            speaker_name=speaker_name,
            structured_override=override,
        )

    # 2. Register Mode-A offline derived multi-premise constraints via AND/OR hyperedges (for arm_4_graph!)
    if include_derived_bridges:
        for dc in writer_obj.get("derived_constraints") or []:
            if not isinstance(dc, dict) or not str(dc.get("proposition", "")).strip():
                continue
            prem_sids = [str(s).strip() for s in (dc.get("premise_source_ids") or []) if str(s).strip()]
            prem_aids: list[str] = []
            for psid in prem_sids:
                aids = [aid for aid in bank.atoms_by_source.get(psid, []) if bank.atoms[aid].status == "active"]
                if aids:
                    prem_aids.append(aids[0])
            if len(prem_aids) < 2:
                continue
            conf = float(dc.get("confidence", 0.88))
            raw_dscope = dc.get("scope")
            if isinstance(raw_dscope, dict):
                dscope = {str(k): str(v) for k, v in raw_dscope.items() if str(k).strip() and str(v).strip()}
            elif isinstance(raw_dscope, str) and raw_dscope.strip().lower() not in ("", "global", "all", "any", "none"):
                dscope = {"context": raw_dscope.strip()[:80]}
            else:
                dscope = {}
            d_entity = str(dc.get("entity", "")).strip()[:80]
            d_prop = str(dc["proposition"]).strip()[:350]
            d_slot = canonicalize_slot(str(dc.get("slot", "derived_requirement")).strip()[:80], entity=d_entity, proposition=d_prop)
            node = ConditionalNode(
                node_id=bank.next_node_id(),
                proposition=d_prop,
                rule_kind=str(dc.get("rule_kind", "hard_constraint")),
                owner="self",
                owner_name=speaker_name,
                entity=d_entity,
                slot=d_slot,
                value=str(dc.get("value", "")).strip()[:120],
                scope=dscope,
                scope_provenance=str(dc.get("scope_provenance", ""))[:200],
                triggers=[str(t).strip()[:120] for t in (dc.get("triggers") or []) if str(t).strip()][:3],
                rationale=str(dc.get("rationale", ""))[:220],
                support_bit=1,
                support_score=conf,
                derived=True,
            )
            registered = writer._register_node_with_scope_edges(
                bank,
                node,
                premise_atom_ids=prem_aids,
                discovery_path_atoms=prem_aids,
                confidence=conf,
                rationale=node.rationale,
            )
            bank.node_vecs[registered.node_id] = embedder.embed([registered.search_text()])[0]

    return bank


def _bm25_context(case: dict[str, Any], max_chars: int = MAX_ONLINE_CHARS) -> dict[str, Any]:
    texts = [u["text"] for u in case["units"]]
    bm25 = SimpleBM25(texts)
    scores = bm25.scores(case["query"])
    order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))
    blocks: list[str] = []
    sids: list[str] = []
    used = 0
    for idx in order:
        u = case["units"][idx]
        block = f"[{u['source_id']}]\n{u['text']}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block[: max(400, max_chars - used)])
        sids.append(u["source_id"])
        used += len(blocks[-1]) + 6
        if len(blocks) >= 8:
            break
    ctx = "=== Retrieved History (BM25-RAG) ===\n" + "\n\n---\n\n".join(blocks)
    return {"context": ctx[:max_chars], "selected_source_ids": sids, "context_chars": len(ctx[:max_chars])}


def process_benchmark(bench: str, *, out_dir: Path | None = None) -> None:
    visible_file = DATA_DIR / f"{bench}_pilot_6_visible.json"
    cases = json.loads(visible_file.read_text(encoding="utf-8"))
    options_map = (
        json.loads((DATA_DIR / "persona_pilot_6_options.json").read_text(encoding="utf-8"))
        if bench == "persona"
        else {}
    )
    target_out = out_dir or OUT_DIR
    target_out.mkdir(parents=True, exist_ok=True)

    cfg = DUDHGConfig(
        seed_top_k=6,
        expansion_budget=8,
        conflict_reserved_budget=3,
        final_top_k=8,
        max_context_chars=MAX_ONLINE_CHARS,
    )
    embedder = LocalHashEmbedder()
    reranker = LocalBM25Reranker()
    retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)

    arms_data: dict[str, list[dict[str, Any]]] = {
        "query_only": [],
        "bm25_rag": [],
        "3a_no_bridge_graph": [],
        "3b_group": [],
        "arm_4_graph": [],
    }
    telemetry: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        w_path = OUT_DIR / f"{bench}_writer_{idx}.json"
        if not w_path.exists():
            raise FileNotFoundError(f"Missing writer output: {w_path}")
        writer_obj = json.loads(w_path.read_text(encoding="utf-8"))

        # Arm 0: Query-Only
        base_entry = {
            "idx": idx,
            "case_id": case["case_id"],
            "query": case["query"],
            **({"options": options_map[case["case_id"]]["options"]} if bench == "persona" else {}),
        }
        arms_data["query_only"].append({**base_entry, "context": "(No historical memory provided.)", "context_chars": 0})

        # Arm 1: Pure BM25-RAG (same online budget)
        bm = _bm25_context(case, max_chars=MAX_ONLINE_CHARS)
        arms_data["bm25_rag"].append({**base_entry, **bm})

        # Ablation Arm 3a: Decoupled no-bridge bank (`include_derived_bridges=False`)
        bank_nobridge = _build_bank_from_writer_json(case, writer_obj, domain=bench, include_derived_bridges=False)
        ret_3a = retriever.retrieve(bank_nobridge, case["query"], query_scope={}, arm="arm_4_graph")
        asm_3a = assembler.assemble(bank_nobridge, ret_3a)
        arms_data["3a_no_bridge_graph"].append(
            {
                **base_entry,
                "context": asm_3a["context"],
                "selected_source_ids": asm_3a["selected_source_ids"],
                "context_chars": asm_3a["context_chars"],
                "briefing": asm_3a["briefing"],
            }
        )

        # TRUE SAME-POOL SHARED BANK: BOTH `3b_group` and `arm_4_graph` operate on the
        # EXACT SAME `bank_shared` (identical atoms, derived nodes, hyperedges, and maintenance)!
        bank_shared = _build_bank_from_writer_json(case, writer_obj, domain=bench, include_derived_bridges=True)

        ret_3b = retriever.retrieve(bank_shared, case["query"], query_scope={}, arm="3b_group")
        asm_3b = assembler.assemble(bank_shared, ret_3b)
        arms_data["3b_group"].append(
            {
                **base_entry,
                "context": asm_3b["context"],
                "selected_source_ids": asm_3b["selected_source_ids"],
                "context_chars": asm_3b["context_chars"],
                "briefing": asm_3b["briefing"],
            }
        )

        ret_g = retriever.retrieve(bank_shared, case["query"], query_scope={}, arm="arm_4_graph")
        asm_g = assembler.assemble(bank_shared, ret_g)
        arms_data["arm_4_graph"].append(
            {
                **base_entry,
                "context": asm_g["context"],
                "selected_source_ids": asm_g["selected_source_ids"],
                "context_chars": asm_g["context_chars"],
                "briefing": asm_g["briefing"],
            }
        )

        telemetry.append(
            {
                "case_id": case["case_id"],
                "n_raw_units": len(case["units"]),
                "atoms": len(bank_shared.atoms),
                "nodes_no_bridge": len(bank_nobridge.nodes),
                "nodes_shared_pool": len(bank_shared.nodes),
                "same_pool_verified": True,
                "same_seeds_3b_vs_graph": ret_3b.seed_node_ids == ret_g.seed_node_ids,
                "derived_nodes": bank_shared.stats["derived_nodes_created"],
                "scope_edges": len(bank_shared.scope_edges),
                "conflict_edges": sum(1 for e in bank_shared.scope_edges if e.relation == "CONFLICT"),
                "state_edges": len(bank_shared.state_edges),
                "retracted_nodes": bank_shared.stats["nodes_retracted"],
                "chars_bm25": bm["context_chars"],
                "chars_3b": asm_3b["context_chars"],
                "chars_graph": asm_g["context_chars"],
                "ops_3b": ret_3b.expansion_ops,
                "ops_graph": ret_g.expansion_ops,
            }
        )

    for arm_name, items in arms_data.items():
        (target_out / f"{bench}_reader_pack_{arm_name}.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (target_out / f"{bench}_engine_telemetry.json").write_text(
        json.dumps(telemetry, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"=== {bench.upper()} True Same-Pool Engine Telemetry (out={target_out.name}) ===")
    for t in telemetry:
        print(json.dumps(t, ensure_ascii=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run true same-pool pilot engine replay.")
    parser.add_argument("benchmarks", nargs="*", default=["pal", "persona"])
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "pilot_outputs_v32")
    cli_args = parser.parse_args()
    for b in cli_args.benchmarks:
        process_benchmark(b, out_dir=cli_args.out_dir)
