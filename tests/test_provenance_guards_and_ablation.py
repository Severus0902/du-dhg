"""Unit tests for Provenance Guards (provenance & revocation guards),
Same-Pool Controlled Comparison (`3b_group` vs `arm_4_graph`), and 4-Tool Agent Fallback."""
from __future__ import annotations

import json
import unittest

from du_dhg import (
    DUDHGWriter,
    DUDHGBank,
    DUDHGConfig,
    DualChannelGraphRetriever,
    GraphSearchEnv,
    LocalBM25Reranker,
    LocalHashEmbedder,
    MultiTurnGraphAgent,
    RawUnit,
    DecisionBriefingAssembler,
)


class TestProvenanceGuardsAndAblation(unittest.TestCase):
    def test_sim_speaker_guard_third_party_suppression_and_raw_span_revocation(self) -> None:
        cfg = DUDHGConfig(bridge_enabled=False, revoke_gate_top1=1.0, revoke_fallback_gate=1.0)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="persona", user_id="u_sim")

        # 1. Speaker self-consistency guard: Writer mistakenly tags speaker "Alice" as other_in_text -> fixed to self!
        res1 = writer.ingest_unit(
            bank,
            RawUnit("U000", "Alice: I love dark roast espresso.\nAssistant: Got it!"),
            speaker_name="Alice",
            structured_override={
                "interaction_type": "third_party_text_task",
                "atoms": [
                    {
                        "owner": "other_in_text",
                        "owner_name": "Alice",
                        "rule_kind": "soft_preference",
                        "entity": "coffee",
                        "slot": "coffee_roast",
                        "value": "dark_roast",
                        "proposition": "Alice loves dark roast espresso",
                    }
                ],
            },
        )
        a1 = bank.atoms[res1["atoms_created"][0]]
        self.assertEqual(a1.owner, "self")
        self.assertEqual(bank.unit_meta["U000"]["interaction_type"], "user_editing_own_text")

        # 2. Third-party text task suppresses junk self meta-card
        res2 = writer.ingest_unit(
            bank,
            RawUnit("U001", "Alice: Please polish Jamie's blog post about loving stand-up comedy."),
            speaker_name="Alice",
            structured_override={
                "interaction_type": "third_party_text_task",
                "atoms": [
                    {
                        "owner": "other_in_text",
                        "owner_name": "Jamie",
                        "rule_kind": "soft_preference",
                        "entity": "comedy",
                        "slot": "hobby",
                        "value": "standup_comedy",
                        "proposition": "Jamie loves stand-up comedy",
                        "forbidden_scope": "Do NOT attribute stand-up comedy to Alice; belongs to Jamie.",
                    },
                    {
                        "owner": "self",
                        "owner_name": "Alice",
                        "rule_kind": "fact",
                        "entity": "blog",
                        "slot": "meta",
                        "value": "edited_post",
                        "proposition": "Alice asked to polish a blog post",
                    },
                ],
            },
        )
        self.assertEqual(len(res2["atoms_created"]), 1)
        self.assertEqual(bank.atoms[res2["atoms_created"][0]].owner, "other_in_text")

        # 3. Raw-only multi-sentence turn + withdrawal fallback retires ONLY the matching sentence span!
        writer.ingest_unit(
            bank,
            RawUnit("U002", "Alice: I enjoy Balkan pop playlists. I also cycle every weekend.\nAssistant: Nice!"),
            speaker_name="Alice",
            structured_override={"interaction_type": "general_qa", "atoms": []},
        )
        writer.ingest_unit(
            bank,
            RawUnit("U003", "Alice: Please forget my Balkan pop playlist preference."),
            speaker_name="Alice",
            structured_override={"interaction_type": "withdrawal_request", "atoms": []},
        )
        # Auto-withdrawal保底卡 created + L0 fallback retired Balkan pop span while keeping cycling span!
        self.assertEqual(len(bank.atoms_by_source["U003"]), 1)
        self.assertTrue(bank.atoms[bank.atoms_by_source["U003"][0]].is_withdrawal)
        retired_spans = bank.unit_meta.get("U002", {}).get("retired_spans", {})
        self.assertTrue(any("Balkan pop" in sp for sp in retired_spans))
        self.assertFalse(any("cycle every weekend" in sp for sp in retired_spans))

    def test_same_pool_3b_group_vs_arm4_graph_budget_protection(self) -> None:
        # Tight expansion budget = 1 with many noisy same-entity flat peers + 1 critical CONFLICT peer.
        # Under identical budget=1, Arm 4 prioritizes the typed CONFLICT edge while 3b_group burns budget on flat peers!
        cfg = DUDHGConfig(bridge_enabled=False, seed_top_k=1, expansion_budget=1, conflict_reserved_budget=1)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="task", user_id="u_ablation")

        # Noise peers sharing entity "deploy_pipeline" on unrelated slots
        for idx in range(3):
            writer.ingest_unit(
                bank,
                RawUnit(f"N{idx}", f"User: deploy_pipeline auxiliary setting {idx}."),
                structured_override={
                    "interaction_type": "user_self_sharing",
                    "atoms": [
                        {
                            "owner": "self",
                            "rule_kind": "soft_preference",
                            "entity": "deploy_pipeline",
                            "slot": f"aux_slot_{idx}",
                            "value": f"val_{idx}",
                            "proposition": f"deploy_pipeline auxiliary note {idx}",
                            "anchors": ["deploy_pipeline"],
                            "confidence": 0.60,
                        }
                    ],
                },
            )

        # Two conflicting same-slot rules on entity "deploy_pipeline"
        writer.ingest_unit(
            bank,
            RawUnit("C1", "User: deploy_pipeline release window must be Friday night."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "deploy_pipeline",
                        "slot": "release_window",
                        "value": "friday_night",
                        "proposition": "deploy_pipeline release window must be Friday night",
                        "scope": {"environment": "prod"},
                        "scope_provenance": "prod",
                        "anchors": ["deploy_pipeline"],
                        "triggers": ["deploy_pipeline release schedule"],
                        "confidence": 0.95,
                    }
                ],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("C2", "User: deploy_pipeline release window must never be Friday; use Tuesday."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "deploy_pipeline",
                        "slot": "release_window",
                        "value": "tuesday_morning",
                        "proposition": "deploy_pipeline release window must be Tuesday morning",
                        "scope": {"environment": "prod"},
                        "scope_provenance": "prod",
                        "anchors": ["deploy_pipeline"],
                        "triggers": ["deploy_pipeline release schedule"],
                        "confidence": 0.94,
                    }
                ],
            },
        )

        retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        q = "What is the deploy_pipeline release window for Friday night prod?"
        r_flat = retriever.retrieve(bank, q, query_scope={"environment": "prod"}, arm="3b_group")
        r_graph = retriever.retrieve(bank, q, query_scope={"environment": "prod"}, arm="arm_4_graph")

        # Same exact seed!
        self.assertEqual(r_flat.seed_node_ids, r_graph.seed_node_ids)
        # Arm 4 Graph explicitly catches the CONFLICT peer in 1 expansion op!
        self.assertEqual(len(r_graph.adjudication.clarify_conflicts), 1)
        self.assertLessEqual(r_graph.expansion_ops, r_flat.expansion_ops)

    def test_4tool_agent_fallback_traces_graph_and_finalizes(self) -> None:
        cfg = DUDHGConfig(bridge_enabled=False, agent_max_steps=3)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="persona", user_id="u_agent")
        writer.ingest_unit(
            bank,
            RawUnit("U001", "User: I strongly prefer window seats on overnight flights."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "soft_preference",
                        "entity": "flight",
                        "slot": "seat",
                        "value": "window",
                        "proposition": "User prefers window seats on overnight flights",
                        "triggers": ["book flight seat"],
                    }
                ],
            },
        )

        steps = iter(
            [
                json.dumps({"thought": "Check L2 graph", "tool": "search_l2_graph", "args": {"query": "flight seat"}}),
                json.dumps({"thought": "Trace node", "tool": "trace_and_peek", "args": {"ids": ["C0001"]}}),
                json.dumps({"thought": "Done", "tool": "finalize_briefing", "args": {"use_ids": ["U001"], "exclude_items": []}}),
            ]
        )
        agent = MultiTurnGraphAgent(generate_fn=lambda *_a, **_kw: (next(steps), "stop"), cfg=cfg)
        env = GraphSearchEnv(bank, cfg=cfg)
        ep = agent.run(env, "Book me a flight seat")
        self.assertEqual(ep["final_args"]["use_ids"], ["U001"])
        self.assertIn("U001", ep["seen_sids"])


if __name__ == "__main__":
    unittest.main()
