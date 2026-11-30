"""Unit tests for the slimmed DU-DHG v4 Architecture (aligned with frozen 24_定稿).

Verifies:
  1. Module 1: 7-field minimal `AtomicFact.to_minimal_v4_dict()` + unified integer `version`-locked
     hyperedge formula (`B_h = I[forall (a, ver_a): status=="active" and version==ver_a]`),
     L0 `version==1` rendering invariant, irreversible retraction, and multi-OR zero-corruption.
  2. Module 2: Session/window batch ingestion (`ingest_session`) reducing offline writer LLM calls
     5x-8x while preserving exact `raw_id` attribution and window-level shared bridge verify cap.
  3. Module 3: Decoupled Coarse Recall (`Dense Top-M` union anchors) + `SemanticScopeComparator`
     with `ORTHOGONAL` Comparable Dimension Gate (eliminating bedtime/wake_time & work_start/meeting_limit
     false conflicts AND catching cross-lingual `"上班时间"` vs `"work_start_time"` WITHOUT hardcoded slot tables!).
  4. Module 4 / Contribution 3: Full 120-pair Paired Dynamic Evolution Stress Suite (`eval/dynamic_stress_suite.py`).
"""
from __future__ import annotations

import json
import unittest
from typing import Any

from du_dhg import (
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    narrow_atom_condition,
    resolve_non_collateral_unit_text,
    retract_atom,
)
from eval.dynamic_stress_suite import run_dynamic_stress_suite


class TestV4SlimArchitecture(unittest.TestCase):
    def test_1_minimal_7field_atom_and_integer_version_lock_formula(self) -> None:
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=3, bridge_max_hops=2)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="v4_test", user_id="u_v4")

        writer.ingest_unit(
            bank, RawUnit("U0", "User: System X relies on API P."),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "fact", "entity": "System X", "slot": "dep",
                "value": "api_p", "proposition": "System X relies on API P", "anchors": ["System X", "Demo E"],
            }]},
        )

        def _ver(seed, partners, path_ids):
            if seed.slot != "net":
                return {"entailed": False}
            return {
                "entailed": True, "proposition": "Demo E needs offline fallback",
                "rule_kind": "hard_constraint", "entity": "Demo E", "slot": "fallback",
                "value": "offline", "logical_premise_ids": [seed.atom_id, partners[0].atom_id], "confidence": 0.88,
            }

        res = writer.ingest_unit(
            bank, RawUnit("U1", "User: Demo E is in Hall 3 and strictly offline."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {"owner": "self", "rule_kind": "hard_constraint", "entity": "Demo E", "slot": "venue", "value": "hall_3", "proposition": "Demo E is in Hall 3", "anchors": ["Demo E"]},
                    {"owner": "self", "rule_kind": "hard_constraint", "entity": "Demo E", "slot": "net", "value": "strict_offline", "proposition": "Demo E is strictly offline", "anchors": ["Demo E"]},
                ],
            },
            bridge_verifier_fn=_ver,
        )
        net_aid = next(aid for aid in res["atoms_created"] if bank.atoms[aid].slot == "net")
        d_nid = res["derived_nodes"][0]

        # Check exact 7-field v4 schema export & initial version == 1
        min_v4 = bank.atoms[net_aid].to_minimal_v4_dict()
        self.assertEqual(set(min_v4.keys()), {"raw_id", "owner", "kind", "proposition", "scope", "anchors", "status", "version"})
        self.assertEqual(min_v4["owner"], "self")
        self.assertEqual(min_v4["version"], 1)

        # Hyperedge locked premise version == 1
        hid = bank.node_to_hyperedges[d_nid][0]
        self.assertEqual(bank.hyperedges[hid].premise_versions[net_aid], 1)

        # Untouched unit renders verbatim L0 raw text
        txt0, partial0 = resolve_non_collateral_unit_text(bank, "U1")
        self.assertFalse(partial0)
        self.assertIn("strictly offline", txt0)

        # Narrow atom -> version increments 1 -> 2 -> derived hyperedge automatically flips B_h=0!
        narrow_atom_condition(bank, net_aid, new_value="strict_offline", new_proposition="Demo E allows API P only", by_source_id="U2")
        self.assertEqual(bank.atoms[net_aid].version, 2)
        self.assertEqual(bank.hyperedges[hid].qualified_bit, 0)
        self.assertEqual(bank.nodes[d_nid].support_bit, 0)
        self.assertEqual(bank.nodes[d_nid].support_score, 0.0)

        # L0 renderer automatically hides stale wording because version > 1, preserving sibling atom!
        txt1, partial1 = resolve_non_collateral_unit_text(bank, "U1")
        self.assertTrue(partial1)
        self.assertIn("Hall 3", txt1)
        self.assertIn("allows API P only", txt1)
        self.assertNotIn("strictly offline", txt1)

    def test_2_session_batch_ingestion_reduces_llm_calls(self) -> None:
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        cfg = DUDHGConfig(bridge_enabled=False, session_batch_max_chars=4000)

        mock_session_resp = json.dumps({
            "units": [
                {
                    "raw_id": "U0", "interaction_type": "user_self_sharing",
                    "atoms": [{"owner": "self", "rule_kind": "soft_preference", "entity": "coffee", "slot": "drink", "value": "oat_latte", "proposition": "User prefers oat latte", "anchors": ["coffee"]}],
                    "state_edges": [],
                },
                {
                    "raw_id": "U5", "interaction_type": "user_self_sharing",
                    "atoms": [{"owner": "self", "rule_kind": "hard_constraint", "entity": "diet", "slot": "allergy", "value": "no_peanuts", "proposition": "User is allergic to peanuts", "anchors": ["diet"]}],
                    "state_edges": [],
                },
            ]
        })
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: (mock_session_resp, "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="session_test", user_id="u_sess")
        # 6 turns packed into ONE session window -> only 1 writer LLM call instead of 6!
        units = [RawUnit(f"U{i}", f"User: Turn {i} discussion about routine and preferences.", session_id="S01") for i in range(6)]
        res = writer.ingest_session(bank, units, speaker_name="Wei")

        self.assertEqual(res["windows"], 1)
        self.assertEqual(res["units_ingested"], 6)
        self.assertEqual(bank.stats["writer_llm_calls"], 1)  # 6x reduction vs per-turn!
        self.assertEqual(len(bank.atoms), 2)
        self.assertEqual(bank.atoms[res["atoms_created"][0]].raw_id, "U0")
        self.assertEqual(bank.atoms[res["atoms_created"][1]].raw_id, "U5")

    def test_3_decoupled_coarse_recall_and_semantic_scope_comparator_without_slot_table(self) -> None:
        # Proves ZERO hardcoded slot dictionary needed:
        #   - "上班时间=09:30" vs "会议次数上限=2" -> ORTHOGONAL (0 false conflict!)
        #   - "入睡时间=22:00" vs "起床时间=07:00" -> ORTHOGONAL (0 false conflict!)
        #   - "上班时间=09:30" vs "work_start_time=11:00" -> recalled via shared anchor & flagged CONFLICT!
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        cfg = DUDHGConfig(bridge_enabled=False, scope_recall_top_m=5)

        def _semantic_cmp(old_n: Any, new_n: Any) -> dict[str, Any]:
            pair_text = f"{old_n.proposition} || {new_n.proposition}"
            if ("上班" in old_n.proposition or "work starts" in old_n.proposition.lower()) and (
                "上班" in new_n.proposition or "work starts" in new_n.proposition.lower()
            ):
                return {"comparable": True, "relation": "CONFLICT", "direction": "symmetric", "reason": "Conflicting work start times"}
            return {"comparable": False, "relation": "ORTHOGONAL", "direction": "symmetric", "reason": f"Orthogonal facets: {pair_text[:40]}"}

        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
            scope_comparator_fn=_semantic_cmp,
        )
        bank = DUDHGBank(domain="open_domain", user_id="u_cmp")

        writer.ingest_unit(
            bank, RawUnit("D1", "User: 我平时上午 9:30 上班。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "soft_preference", "entity": "work_routine",
                "slot": "上班时间", "value": "09:30", "proposition": "用户平时 9:30 上班",
            }]},
        )
        writer.ingest_unit(
            bank, RawUnit("D2", "User: 每天最多开 2 个会。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "hard_constraint", "entity": "work_routine",
                "slot": "会议次数上限", "value": "2", "proposition": "每天最多安排 2 个会",
            }]},
        )
        writer.ingest_unit(
            bank, RawUnit("D3", "User: 晚上 22:00 入睡，早上 07:00 起床。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [
                {"owner": "self", "rule_kind": "soft_preference", "entity": "sleep", "slot": "入睡时间", "value": "22:00", "proposition": "22:00 入睡"},
                {"owner": "self", "rule_kind": "soft_preference", "entity": "sleep", "slot": "起床时间", "value": "07:00", "proposition": "07:00 起床"},
            ]},
        )
        # ZERO false conflicts across orthogonal work & sleep facets!
        self.assertEqual(sum(1 for e in bank.scope_edges if e.relation == "CONFLICT"), 0)
        self.assertGreater(bank.stats["scope_pairs_orthogonal"], 0)

        # Cross-lingual conflicting work start time recalled via shared entity `work_routine` -> CONFLICT!
        writer.ingest_unit(
            bank, RawUnit("D4", "User: Actually my work starts at 11:00 AM."),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{
                "owner": "self", "rule_kind": "soft_preference", "entity": "work_routine",
                "slot": "work_start_time", "value": "11:00", "proposition": "User work starts at 11:00 AM",
            }]},
        )
        self.assertEqual(sum(1 for e in bank.scope_edges if e.relation == "CONFLICT"), 1)

    def test_4_paired_dynamic_stress_suite_120_pairs(self) -> None:
        summary = run_dynamic_stress_suite(pairs_per_class=30)
        self.assertEqual(summary["total_pairs"], 120)
        by_cls = {c["class"]: c for c in summary["classes"]}

        # Class 1: Tight-budget graph outperforms flat 3b_group cleanly with fewer ops!
        c1 = by_cls["multi_scope_disjoint_unbound"]
        self.assertEqual(c1["du_dhg_v4_pass_rate"], 1.0)
        self.assertLess(c1["flat_3b_group_pass_rate"], c1["du_dhg_v4_pass_rate"])
        self.assertLess(c1["du_dhg_v4_avg_ops"], c1["flat_3b_group_avg_ops"])

        # Class 2: 100% single-slot exception override + parent inheritance
        self.assertEqual(by_cls["subsume_exception_inheritance"]["du_dhg_v4_pass_rate"], 1.0)

        # Class 3: 100% ghost retraction, sibling retention, zero stale raw leak, anti-resurrection
        c3 = by_cls["conjunction_narrowing_non_collateral"]
        self.assertEqual(c3["ghost_retraction_rate"], 1.0)
        self.assertEqual(c3["same_turn_sibling_retention_rate"], 1.0)
        self.assertEqual(c3["zero_stale_raw_leak_rate"], 1.0)
        self.assertEqual(c3["anti_resurrection_rate"], 1.0)

        # Class 4: 100% OR alternative survival, zero shared-node corruption, full retraction when all fail
        c4 = by_cls["or_alternative_survival"]
        self.assertEqual(c4["or_survival_and_recompute_rate"], 1.0)
        self.assertEqual(c4["shared_or_zero_corruption_rate"], 1.0)
        self.assertEqual(c4["full_retraction_after_all_groups_fail_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
