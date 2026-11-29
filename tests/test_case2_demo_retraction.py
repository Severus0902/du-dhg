"""Case 2 tests: On-Site Demo E — Mode-A Bounded Bridge, S18 Partial Narrowing,
Same-Turn Non-Collateral Retention, and OR Alternative Support Group Survival."""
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
    SupportHyperedge,
    evaluate_hyperedge,
    recompute_node,
    resolve_non_collateral_unit_text,
)


class TestCase2DemoERetraction(unittest.TestCase):
    def _build_bank_through_s14(self) -> tuple[DUDHGBank, DUDHGWriter, str, str, str]:
        cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=3, bridge_max_hops=2)
        embedder = LocalHashEmbedder()
        reranker = LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="task", user_id="u_demo")

        writer.ingest_unit(
            bank,
            RawUnit("S4", "User: 系统 X 核心流程依赖公网 API P。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "fact",
                        "entity": "System X",
                        "slot": "external_dependency",
                        "value": "requires_api_p",
                        "proposition": "系统 X 核心流程依赖公网 API P",
                        "anchors": ["System X", "API P"],
                        "confidence": 0.90,
                    }
                ],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("S11", "User: 现场交付演示 E 使用系统 X 跑通核心流程。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "goal",
                        "entity": "Demo E",
                        "slot": "demo_system",
                        "value": "uses_system_x",
                        "proposition": "演示 E 使用系统 X 跑通核心流程",
                        "scope": {"event": "demo_e"},
                        "scope_provenance": "演示 E",
                        "anchors": ["Demo E", "System X"],
                        "confidence": 0.92,
                    }
                ],
            },
        )

        def bridge_verifier(seed, partners, path_ids):
            all_atoms = [seed] + partners
            slots = {a.slot: a for a in all_atoms}
            if {"network_access", "demo_system", "external_dependency"} <= set(slots):
                net_a = slots["network_access"]
                return {
                    "entailed": True,
                    "proposition": "演示 E 时段公网 API P 不可达，须准备离线替代方案",
                    "rule_kind": "hard_constraint",
                    "entity": "Demo E",
                    "slot": "offline_fallback",
                    "value": "require_offline_fallback",
                    "scope": {"event": "demo_e"},
                    "scope_provenance": "演示 E 时段",
                    "logical_premise_ids": [a.atom_id for a in all_atoms],
                    "required_atom_values": {net_a.atom_id: "intranet_only"},
                    "confidence": 0.89,
                    "triggers": ["演示 E 上场前限制"],
                    "rationale": "3-premise conjunction: S4 + S11 + S14(intranet_only)",
                }
            return {"entailed": False}

        res_s14 = writer.ingest_unit(
            bank,
            RawUnit("S14", "User: 演示 E 安排在三楼大会议室，且 E 的演示时段仅能访问局域内网。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "venue",
                        "value": "3f_grand_hall",
                        "proposition": "演示 E 安排在三楼大会议室",
                        "scope": {"event": "demo_e"},
                        "scope_provenance": "演示 E",
                        "anchors": ["Demo E"],
                        "confidence": 0.95,
                    },
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "network_access",
                        "value": "intranet_only",
                        "proposition": "演示 E 时段仅能访问局域内网（其他公网未获准）",
                        "scope": {"event": "demo_e"},
                        "scope_provenance": "演示 E 时段",
                        "anchors": ["Demo E"],
                        "confidence": 0.94,
                    },
                ],
            },
            bridge_verifier_fn=bridge_verifier,
        )
        derived_nid = res_s14["derived_nodes"][0]
        venue_aid = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "venue")
        net_aid = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "network_access")
        return bank, writer, derived_nid, venue_aid, net_aid

    def test_bounded_bridge_and_s18_partial_narrowing_preserves_venue(self) -> None:
        bank, writer, derived_nid, venue_aid, net_aid = self._build_bank_through_s14()

        # Verify bounded candidate generation respected <= K_r + K_r^2
        kr = writer.cfg.bridge_kr
        self.assertLessEqual(bank.stats["bridge_candidates_generated"], 2 * (kr + kr * kr))
        self.assertEqual(bank.nodes[derived_nid].support_bit, 1)
        self.assertAlmostEqual(bank.nodes[derived_nid].support_score, 0.89, places=2)

        # Ingest S18 partial narrowing
        res_s18 = writer.ingest_unit(
            bank,
            RawUnit("S18", "User: 经现场验证，演示 E 时段系统 X 可通过获准链路访问所需 API P，且无独立离线要求。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "bypass_rerank_gate": True,
                "atoms": [],
                "state_edges": [
                    {
                        "relation": "NARROWS",
                        "target_source_id": "S14",
                        "target_atom_id": net_aid,
                        "new_value": "intranet_plus_approved_api_p",
                        "new_proposition": "演示 E 时段允许内网及获准访问 API P（其他公网仍未获准）",
                        "reason": "S18 approved API P access",
                    }
                ],
            },
        )
        rep = res_s18["maintenance_reports"][0]
        # Offline fallback derived node must be retracted with B_v=0 and c(v)=0.0!
        self.assertIn(derived_nid, rep.retracted_nodes)
        self.assertEqual(bank.nodes[derived_nid].support_bit, 0)
        self.assertEqual(bank.nodes[derived_nid].support_score, 0.0)

        # Same-turn sibling atom a1 ("三楼大会议室") MUST remain active (zero collateral damage)!
        self.assertEqual(bank.atoms[venue_aid].status, "active")
        self.assertIn(venue_aid, rep.preserved_sibling_atoms)

        # Narrowed network_access atom remains active for other public internet!
        self.assertEqual(bank.atoms[net_aid].status, "active")
        self.assertEqual(bank.atoms[net_aid].value, "intranet_plus_approved_api_p")

        # Retrieval after S18 excludes retracted offline fallback while keeping venue & narrowed network rule
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=writer.cfg)
        assembled = DecisionBriefingAssembler(cfg=writer.cfg).assemble(
            bank, retriever.retrieve(bank, "演示 E 上场前还需要核查哪些限制？", query_scope={"event": "demo_e"})
        )
        self.assertNotIn(derived_nid, assembled["active_hard_ids"])
        self.assertIn("三楼大会议室", assembled["briefing"])
        self.assertIn("其他公网仍未获准", assembled["briefing"])

    def test_alternative_support_group_or_retention(self) -> None:
        bank, writer, derived_nid, _, net_aid = self._build_bank_through_s14()

        # Add an independent alternative premise (e.g., customer audit policy demands offline mode regardless of API P)
        res_alt = writer.ingest_unit(
            bank,
            RawUnit("S15", "User: 客户安全审计制度独立要求演示 E 必须提供离线备份模式。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "audit_offline",
                        "value": "audit_requires_offline",
                        "proposition": "客户安全审计制度独立要求演示 E 提供离线备份模式",
                        "anchors": ["Demo E"],
                        "confidence": 0.77,
                    }
                ],
            },
        )
        alt_aid = res_alt["atoms_created"][0]
        alt_hedge = SupportHyperedge(
            edge_id=bank.next_hyperedge_id(),
            target_node_id=derived_nid,
            premise_atom_ids=[alt_aid],
            confidence=0.77,
            rationale="Independent customer audit requirement",
        )
        evaluate_hyperedge(bank, alt_hedge)
        bank.add_hyperedge(alt_hedge)
        recompute_node(bank, derived_nid)
        # Before S18: max(0.89, 0.77) = 0.89
        self.assertAlmostEqual(bank.nodes[derived_nid].support_score, 0.89, places=2)

        # Now apply S18 narrowing: first hyperedge fails (B_h1=0), second survives (B_h2=1) -> B_v stays 1, c(v) drops to 0.77!
        res_s18 = writer.ingest_unit(
            bank,
            RawUnit("S18", "User: 演示 E 可访问 API P。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "bypass_rerank_gate": True,
                "atoms": [],
                "state_edges": [
                    {
                        "relation": "NARROWS",
                        "target_source_id": "S14",
                        "target_atom_id": net_aid,
                        "new_value": "intranet_plus_approved_api_p",
                        "new_proposition": "允许内网及获准访问 API P",
                        "reason": "S18",
                    }
                ],
            },
        )
        rep = res_s18["maintenance_reports"][0]
        self.assertIn(derived_nid, rep.retained_via_alternative)
        self.assertEqual(bank.nodes[derived_nid].support_bit, 1)
        self.assertAlmostEqual(bank.nodes[derived_nid].support_score, 0.77, places=2)

    def test_partial_turn_raw_rendering_hides_only_revoked_atom(self) -> None:
        bank, writer, _, venue_aid, net_aid = self._build_bank_through_s14()
        writer.ingest_unit(
            bank,
            RawUnit("S19", "User: 请忘掉演示 E 的局域内网访问限制。"),
            structured_override={
                "interaction_type": "withdrawal_request",
                "bypass_rerank_gate": True,
                "atoms": [],
                "state_edges": [
                    {"relation": "REVOKES", "target_source_id": "S14", "target_atom_id": net_aid, "reason": "Revoked"}
                ],
            },
        )
        txt, was_partial = resolve_non_collateral_unit_text(bank, "S14")
        self.assertTrue(was_partial)
        self.assertIn("三楼大会议室", txt)
        self.assertNotIn("局域内网", txt)
        self.assertEqual(bank.atoms[venue_aid].status, "active")


if __name__ == "__main__":
    unittest.main()
