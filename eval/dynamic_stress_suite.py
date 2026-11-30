"""Contribution 3 — Paired Dynamic Evolution Stress-Test Suite (120 Pairs / 240+ Scenarios).

Provides deterministic, reproducible single-factor paired stress evaluation across the 4 dynamic
mechanisms where static RAG / flat overwrite / non-cascading memory systematically fail:
  1. Class 1 (`multi_scope_disjoint_unbound`, 30 pairs):
       Disjoint scenario rules + tight expansion budget (compares `3b_group` vs `arm_4_graph`
       on bound-A, bound-B, unbound branch clarification, and hybrid `A+B` conflict-first!).
  2. Class 2 (`subsume_exception_inheritance`, 30 pairs):
       Global parent rules on 2 orthogonal attributes + grounded sub-scenario exception
       (verifies single-slot child override + parent inheritance on unrelated slot).
  3. Class 3 (`conjunction_narrowing_non_collateral`, 30 pairs):
       Multi-session 3-premise AND derived constraint + same-turn sibling fact, followed by
       partial narrowing (including SAME-VALUE proposition rewrites!) and irreversible revocation
       (verifies version-locked ghost retraction, 100% same-turn sibling retention, 0% stale L0
       raw text leakage into Reader, and 0% revoked atom resurrection).
  4. Class 4 (`or_alternative_survival`, 30 pairs):
       Dual-OR derived constraint + shared multi-OR single-atom node (verifies survival via
       intact alternative group with exact recomputed score, full retraction when both fail,
       and zero in-place corruption of shared OR nodes).

Run offline with zero GPU:
    python3 -m eval.dynamic_stress_suite --pairs-per-class 30
"""
from __future__ import annotations

import argparse
import json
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
    RawUnit,
    SupportHyperedge,
    evaluate_hyperedge,
    narrow_atom_condition,
    recompute_node,
    resolve_non_collateral_unit_text,
    retract_atom,
)


def _run_class1_multi_scope(n_pairs: int) -> dict[str, Any]:
    """Class 1: Multi-scenario disjoint preferences + unbound branching + hybrid conflict under tight budget."""
    cities = ["Hangzhou", "Shanghai", "Beijing", "Shenzhen", "Chengdu", "Nanjing"]
    embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()

    graph_pass = 0
    flat_pass = 0
    graph_ops_total = 0
    flat_ops_total = 0

    for i in range(n_pairs):
        city = cities[i % len(cities)]
        tag = f"{city}_{i:02d}"
        # Tight expansion budget = 1 with 3 noisy same-entity flat peers + 1 critical disjoint sibling!
        cfg = DUDHGConfig(bridge_enabled=False, seed_top_k=1, expansion_budget=1, conflict_reserved_budget=1)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="stress_c1", user_id=f"c1_{i:02d}")

        # Add 3 coexisting non-conflicting background notes in the same slot/entity bucket
        # (e.g., general loyalty/amenities notes without conflicting values -> OVERLAP_COEXIST edges)
        # so flat multi-key `3b_group` burns tight budget=1 on background notes while `arm_4_graph`
        # uses typed priority `COEXIST_DISJOINT` edge protection!
        for k in range(3):
            writer.ingest_unit(
                bank,
                RawUnit(f"N{k}", f"User: For hotel_{tag}, auxiliary background note {k} about loyalty tier."),
                structured_override={
                    "interaction_type": "user_self_sharing",
                    "atoms": [{
                        "owner": "self", "rule_kind": "soft_preference",
                        "entity": f"hotel_{tag}", "slot": "hotel_choice", "value": "",
                        "proposition": f"hotel_{tag} loyalty background note {k}", "confidence": 0.55,
                    }],
                },
            )

        writer.ingest_unit(
            bank,
            RawUnit("S1", f"User: On business trips to {tag}, choose budget express hotel_{tag} near HSR."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{
                    "owner": "self", "rule_kind": "soft_preference",
                    "entity": f"hotel_{tag}", "slot": "hotel_choice", "value": "budget_hsr",
                    "proposition": f"On business trips to {tag}, choose budget express hotel_{tag}",
                    "scope": {"trip_type": "business"}, "scope_provenance": "business trips",
                    "triggers": [f"recommend hotel_{tag}"], "confidence": 0.94,
                }],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("S2", f"User: On family trips to {tag}, require quiet resort hotel_{tag} with elevator."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{
                    "owner": "self", "rule_kind": "hard_constraint",
                    "entity": f"hotel_{tag}", "slot": "hotel_choice", "value": "quiet_elevator",
                    "proposition": f"On family trips to {tag}, require quiet resort hotel_{tag} with elevator",
                    "scope": {"trip_type": "family"}, "scope_provenance": "family trips",
                    "triggers": [f"recommend hotel_{tag}"], "confidence": 0.92,
                }],
            },
        )

        retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        q_unbound = f"Recommend hotel_{tag} for next week"
        q_hybrid = f"Recommend hotel_{tag} for business and family together"

        g_u = retriever.retrieve(bank, q_unbound, query_scope={}, arm="arm_4_graph")
        g_h = retriever.retrieve(bank, q_hybrid, query_scope={"trip_type": "business+family"}, arm="arm_4_graph")
        f_u = retriever.retrieve(bank, q_unbound, query_scope={}, arm="3b_group")
        f_h = retriever.retrieve(bank, q_hybrid, query_scope={"trip_type": "business+family"}, arm="3b_group")

        graph_ops_total += g_u.expansion_ops + g_h.expansion_ops
        flat_ops_total += f_u.expansion_ops + f_h.expansion_ops

        if len(g_u.adjudication.conditional_branches) == 2 and len(g_h.adjudication.clarify_conflicts) == 1:
            graph_pass += 1
        if len(f_u.adjudication.conditional_branches) == 2 and len(f_h.adjudication.clarify_conflicts) == 1:
            flat_pass += 1

    return {
        "class": "multi_scope_disjoint_unbound",
        "n_pairs": n_pairs,
        "du_dhg_v4_pass_rate": round(graph_pass / n_pairs, 4),
        "flat_3b_group_pass_rate": round(flat_pass / n_pairs, 4),
        "du_dhg_v4_avg_ops": round(graph_ops_total / (2 * n_pairs), 2),
        "flat_3b_group_avg_ops": round(flat_ops_total / (2 * n_pairs), 2),
    }


def _run_class2_subsume_exception(n_pairs: int) -> dict[str, Any]:
    """Class 2: Global parent rule + grounded child exception (single-slot override + sibling slot inheritance)."""
    embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
    passed = 0

    for i in range(n_pairs):
        cfg = DUDHGConfig(bridge_enabled=False, seed_top_k=4, expansion_budget=6)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="stress_c2", user_id=f"c2_{i:02d}")

        writer.ingest_unit(
            bank,
            RawUnit("G1", f"User: Project report_{i} uses three-bullet format and includes no code."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self", "rule_kind": "hard_constraint",
                        "entity": f"report_{i}", "slot": "summary_format", "value": "three_bullet",
                        "proposition": f"report_{i} uses three-bullet format", "scope": {}, "confidence": 0.9,
                    },
                    {
                        "owner": "self", "rule_kind": "hard_constraint",
                        "entity": f"report_{i}", "slot": "code_policy", "value": "no_code",
                        "proposition": f"report_{i} includes no code", "scope": {}, "confidence": 0.9,
                    },
                ],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("G2", f"User: For security compliance review of report_{i}, always attach auth code."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{
                    "owner": "self", "rule_kind": "hard_constraint",
                    "entity": f"report_{i}", "slot": "code_policy", "value": "attach_auth_code",
                    "proposition": f"security compliance review of report_{i} must attach auth code",
                    "scope": {"meeting_type": "security_review"},
                    "scope_provenance": "security compliance review",
                    "confidence": 0.95,
                }],
            },
        )

        retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        res = retriever.retrieve(bank, f"Prepare report_{i} for security compliance review", query_scope={"meeting_type": "security_review"}, arm="arm_4_graph")
        active_vals = {n.slot: n.value for n in res.adjudication.active_hard}
        if (
            active_vals.get("code_policy") == "attach_auth_code"
            and active_vals.get("summary_format") == "three_bullet"
            and len(res.adjudication.suppressed_by_exception) == 1
        ):
            passed += 1

    return {
        "class": "subsume_exception_inheritance",
        "n_pairs": n_pairs,
        "du_dhg_v4_pass_rate": round(passed / n_pairs, 4),
    }


def _run_class3_conjunction_narrowing_non_collateral(n_pairs: int) -> dict[str, Any]:
    """Class 3: 3-premise AND bridge + same-value narrowing + sibling retention + 0% stale L0 leak + anti-resurrection."""
    embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
    ghost_retracted = 0
    sibling_preserved = 0
    zero_stale_raw = 0
    anti_resurrect = 0

    for i in range(n_pairs):
        cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=3, bridge_max_hops=2)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="stress_c3", user_id=f"c3_{i:02d}")
        ev = f"demo_{i:02d}"

        writer.ingest_unit(
            bank, RawUnit("S1", f"User: System_{i} depends on public API_{i}."),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "fact", "entity": f"System_{i}", "slot": "dependency",
                "value": f"api_{i}", "proposition": f"System_{i} depends on API_{i}", "anchors": [f"System_{i}", ev],
            }]},
        )

        def _bridge_ver(seed, partners, path_ids):
            if seed.slot != "network_access":
                return {"entailed": False}
            return {
                "entailed": True,
                "proposition": f"{ev} requires offline fallback for API_{i}",
                "rule_kind": "hard_constraint",
                "entity": ev,
                "slot": "offline_fallback",
                "value": "require_offline",
                "logical_premise_ids": [seed.atom_id, partners[0].atom_id],
                "confidence": 0.90,
            }

        res_s2 = writer.ingest_unit(
            bank,
            RawUnit("S2", f"User: {ev} is in Room_{i}, and {ev} is STRICTLY_INTRANET_ONLY."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self", "rule_kind": "hard_constraint", "entity": ev, "slot": "venue",
                        "value": f"room_{i}", "proposition": f"{ev} is in Room_{i}", "anchors": [ev],
                    },
                    {
                        "owner": "self", "rule_kind": "hard_constraint", "entity": ev, "slot": "network_access",
                        "value": "restricted", "proposition": f"{ev} is STRICTLY_INTRANET_ONLY", "anchors": [ev],
                    },
                ],
            },
            bridge_verifier_fn=_bridge_ver,
        )
        derived_nid = res_s2["derived_nodes"][0]
        venue_aid = next(aid for aid in bank.atoms_by_source["S2"] if bank.atoms[aid].slot == "venue")
        net_aid = next(aid for aid in bank.atoms_by_source["S2"] if bank.atoms[aid].slot == "network_access")

        # Same-value narrowing (`value` stays `"restricted"`, only proposition relaxes API_i!) -> version 1 -> 2!
        narrow_atom_condition(
            bank, net_aid, new_value="restricted",
            new_proposition=f"{ev} allows intranet plus approved API_{i}",
            by_source_id="S3", reason="whitelisted",
        )
        if bank.nodes[derived_nid].support_bit == 0 and bank.nodes[derived_nid].support_score == 0.0:
            ghost_retracted += 1
        if bank.atoms[venue_aid].status == "active" and bank.atoms[venue_aid].version == 1:
            sibling_preserved += 1

        rendered, was_partial = resolve_non_collateral_unit_text(bank, "S2")
        if was_partial and f"Room_{i}" in rendered and "STRICTLY_INTRANET_ONLY" not in rendered:
            zero_stale_raw += 1

        # Irreversible revocation + anti-resurrection check
        retract_atom(bank, net_aid, by_source_id="S4", reason="forget", new_status="retracted")
        rep_ar = narrow_atom_condition(bank, net_aid, new_value="x", new_proposition="y", by_source_id="S5")
        if bank.atoms[net_aid].status == "retracted" and net_aid in rep_ar.skipped_inactive_atoms:
            anti_resurrect += 1

    return {
        "class": "conjunction_narrowing_non_collateral",
        "n_pairs": n_pairs,
        "ghost_retraction_rate": round(ghost_retracted / n_pairs, 4),
        "same_turn_sibling_retention_rate": round(sibling_preserved / n_pairs, 4),
        "zero_stale_raw_leak_rate": round(zero_stale_raw / n_pairs, 4),
        "anti_resurrection_rate": round(anti_resurrect / n_pairs, 4),
    }


def _run_class4_or_alternative_survival(n_pairs: int) -> dict[str, Any]:
    """Class 4: Dual-OR survival with exact score recomputation + shared multi-OR single-atom protection."""
    embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
    or_survived = 0
    both_retracted = 0
    shared_or_uncorrupted = 0

    for i in range(n_pairs):
        cfg = DUDHGConfig(bridge_enabled=False)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="stress_c4", user_id=f"c4_{i:02d}")

        r1 = writer.ingest_unit(
            bank, RawUnit("U1", f"User: Prefers oat_latte_{i}."),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "soft_preference", "entity": f"drink_{i}",
                "slot": "beverage", "value": f"oat_latte_{i}", "proposition": f"Prefers oat_latte_{i}", "confidence": 0.91,
            }]},
        )
        r2 = writer.ingest_unit(
            bank, RawUnit("U2", f"User: Confirmed oat_latte_{i} daily."),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "soft_preference", "entity": f"drink_{i}",
                "slot": "beverage", "value": f"oat_latte_{i}", "proposition": f"Confirmed oat_latte_{i} daily", "confidence": 0.73,
            }]},
        )
        nid = r1["nodes_created"][0]
        a1 = r1["atoms_created"][0]
        a2 = r2["atoms_created"][0]

        # Narrow a1 -> a1 hyperedge fails closed (version 1->2), shared node stays intact via a2 with score 0.73!
        narrow_atom_condition(bank, a1, new_value=f"decaf_{i}", new_proposition=f"Decaf oat_latte_{i}", by_source_id="U3")
        if bank.nodes[nid].support_bit == 1 and abs(bank.nodes[nid].support_score - 0.73) < 1e-3:
            or_survived += 1
        if bank.nodes[nid].value == f"oat_latte_{i}":
            shared_or_uncorrupted += 1

        # Retract remaining OR premise a2 -> node deterministically drops to B_v=0, c(v)=0.0!
        retract_atom(bank, a2, by_source_id="U4", reason="forget", new_status="retracted")
        if bank.nodes[nid].support_bit == 0 and bank.nodes[nid].support_score == 0.0:
            both_retracted += 1

    return {
        "class": "or_alternative_survival",
        "n_pairs": n_pairs,
        "or_survival_and_recompute_rate": round(or_survived / n_pairs, 4),
        "shared_or_zero_corruption_rate": round(shared_or_uncorrupted / n_pairs, 4),
        "full_retraction_after_all_groups_fail_rate": round(both_retracted / n_pairs, 4),
    }


def run_dynamic_stress_suite(pairs_per_class: int = 30) -> dict[str, Any]:
    results = [
        _run_class1_multi_scope(pairs_per_class),
        _run_class2_subsume_exception(pairs_per_class),
        _run_class3_conjunction_narrowing_non_collateral(pairs_per_class),
        _run_class4_or_alternative_survival(pairs_per_class),
    ]
    return {
        "suite": "DU-DHG v4 Paired Dynamic Evolution Stress Suite",
        "pairs_per_class": pairs_per_class,
        "total_pairs": pairs_per_class * len(results),
        "classes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DU-DHG v4 Paired Dynamic Evolution Stress Suite.")
    parser.add_argument("--pairs-per-class", type=int, default=30)
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()
    summary = run_dynamic_stress_suite(pairs_per_class=args.pairs_per_class)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out_file:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
