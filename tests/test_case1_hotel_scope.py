"""Case 1 tests: Hangzhou Hotel — Disjoint Preferences, Unbound Branching, and Hybrid Conflict."""
from __future__ import annotations

import unittest

from du_dhg import (
    DUDHGWriter,
    DUDHGBank,
    DUDHGConfig,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    DecisionBriefingAssembler,
)


class TestCase1HotelScope(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DUDHGConfig(bridge_enabled=False, seed_top_k=1, expansion_budget=4)
        self.embedder = LocalHashEmbedder()
        self.reranker = LocalBM25Reranker()
        self.writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=self.embedder.embed,
            rerank_fn=self.reranker.rerank,
            cfg=self.cfg,
        )
        self.bank = DUDHGBank(domain="persona", user_id="u_hotel")

        self.writer.ingest_unit(
            self.bank,
            RawUnit("S3", "User: 独自出差去杭州时，我偏好住高铁站附近快捷酒店，控预算。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "owner_name": "Wei",
                        "rule_kind": "soft_preference",
                        "entity": "Hangzhou hotel",
                        "slot": "hotel_choice",
                        "value": "near_hsr_express",
                        "proposition": "独自商务行程偏好近高铁站快捷酒店、控预算",
                        "scope": {"trip_type": "business"},
                        "scope_provenance": "独自出差",
                        "anchors": ["杭州", "酒店"],
                        "triggers": ["杭州订酒店"],
                        "confidence": 0.90,
                    }
                ],
            },
        )
        self.writer.ingest_unit(
            self.bank,
            RawUnit("S12", "User: 带父母小孩去杭州家庭出游时，酒店必须有电梯、环境安静，预算放宽。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "owner_name": "Wei",
                        "rule_kind": "hard_constraint",
                        "entity": "Hangzhou hotel",
                        "slot": "hotel_choice",
                        "value": "elevator_quiet_family",
                        "proposition": "携父母小孩家庭行程须有电梯、环境安静、预算放宽",
                        "scope": {"trip_type": "family"},
                        "scope_provenance": "带父母小孩家庭出游",
                        "anchors": ["杭州", "酒店"],
                        "triggers": ["杭州订酒店"],
                        "confidence": 0.92,
                    }
                ],
            },
        )
        self.retriever = DualChannelGraphRetriever(
            embed_fn=self.embedder.embed, rerank_fn=self.reranker.rerank, cfg=self.cfg
        )
        self.assembler = DecisionBriefingAssembler(cfg=self.cfg)

    def test_coexist_disjoint_edge_and_no_overwrite(self) -> None:
        self.assertEqual(len(self.bank.nodes), 2)
        for node in self.bank.nodes.values():
            self.assertEqual(node.support_bit, 1)
            self.assertTrue(node.temporal_active)
        rels = [e.relation for e in self.bank.scope_edges]
        self.assertIn("COEXIST_DISJOINT", rels)

    def test_unbound_query_expands_both_branches_and_clarifies(self) -> None:
        # Even with seed_top_k=1, Arm 4 1-hop COEXIST_DISJOINT pulls the sibling branch!
        res = self.retriever.retrieve(self.bank, "下周去杭州推荐个酒店", query_scope={}, arm="arm_4_graph")
        self.assertEqual(len(res.seed_node_ids), 1)
        self.assertEqual(len(res.expanded_node_ids), 1)
        self.assertTrue(res.adjudication.needs_clarification)
        self.assertEqual(len(res.adjudication.conditional_branches), 2)
        assembled = self.assembler.assemble(self.bank, res)
        self.assertIn("Conditional Branches", assembled["briefing"])

    def test_bound_query_activates_only_matching_scope(self) -> None:
        res = self.retriever.retrieve(
            self.bank, "下周独自出差去杭州推荐个酒店", query_scope={"trip_type": "business"}, arm="arm_4_graph"
        )
        self.assertFalse(res.adjudication.needs_clarification)
        self.assertEqual(len(res.adjudication.active_soft), 1)
        self.assertEqual(res.adjudication.active_soft[0].scope["trip_type"], "business")
        self.assertEqual(len(res.adjudication.excluded_mismatch), 1)

    def test_hybrid_compound_query_triggers_conflict_first_clarification(self) -> None:
        res = self.retriever.retrieve(
            self.bank,
            "下周去杭州既开会又带父母，推荐个酒店",
            query_scope={"trip_type": "business+family"},
            arm="arm_4_graph",
        )
        self.assertTrue(res.adjudication.needs_clarification)
        self.assertEqual(len(res.adjudication.clarify_conflicts), 1)
        # Conflict takes precedence over MATCH — neither conflicting rule is emitted as settled active!
        self.assertEqual(len(res.adjudication.active_hard), 0)
        self.assertEqual(len(res.adjudication.active_soft), 0)
        assembled = self.assembler.assemble(self.bank, res)
        self.assertIn("Unresolved Conflicts", assembled["briefing"])


if __name__ == "__main__":
    unittest.main()
