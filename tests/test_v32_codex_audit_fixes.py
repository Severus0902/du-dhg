"""Regression test suite verifying all 4 Codex Revise audit findings (DU-DHG v3.2).

Covers:
  1. Strict functional slot canonicalization: orthogonal attributes (`上班时间` vs `会议次数上限`)
     NEVER trigger false same-slot `CONFLICT`, while true synonyms/same-slot contradictions DO.
  2. Post-narrowing raw-text isolation: after `NARROWS`, stale un-narrowed raw L0 text
     NEVER leaks into `resolve_non_collateral_unit_text` or the assembled Reader context.
  3. Fail-closed derived hyperedge maintenance: even when `required_atom_values` is omitted,
     narrowing a premise atom deterministically flips derived hyperedges to `B_h=0` unless
     explicitly re-certified, while preserving OR alternatives & sibling atoms.
  4. True same-pool `3b_group` vs `arm_4_graph` (with on-the-fly `scope_edges=None` adjudication
     for `3b_group`), PAL/Persona split contamination quarantine, dual cutoff loader, and
     end-to-end Gate 0 benchmark runner (generation, MCQ scoring, latency, token truncation guard).
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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
    canonicalize_slot,
    evaluate_hyperedge,
    narrow_atom_condition,
    recompute_node,
    resolve_non_collateral_unit_text,
)
from eval.run_benchmark import run_benchmark_suite
from eval.splits import (
    PAL_EXPOSED_DEV_USERS,
    assert_split_clean,
    build_pal_cases_from_raw,
    compute_clean_pal_holdout_users,
)


class TestV32CodexAuditFixes(unittest.TestCase):
    def _make_writer(self, *, bridge_enabled: bool = False) -> tuple[DUDHGWriter, LocalHashEmbedder, LocalBM25Reranker]:
        cfg = DUDHGConfig(bridge_enabled=bridge_enabled, bridge_kr=3, bridge_max_hops=2)
        embedder = LocalHashEmbedder()
        reranker = LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        return writer, embedder, reranker

    def test_1_orthogonal_work_slots_never_false_conflict(self) -> None:
        # Codex caught: `上班时间` and `会议次数上限` collapsed into `work_efficiency` -> false CONFLICT!
        self.assertEqual(canonicalize_slot("上班时间"), "work_start_time")
        self.assertEqual(canonicalize_slot("work_start_time"), "work_start_time")
        self.assertEqual(canonicalize_slot("会议次数上限"), "meeting_limit")
        self.assertEqual(canonicalize_slot("max_daily_meetings"), "meeting_limit")
        self.assertNotEqual(canonicalize_slot("上班时间"), canonicalize_slot("会议次数上限"))

        writer, _, _ = self._make_writer(bridge_enabled=False)
        bank = DUDHGBank(domain="pal", user_id="u_work")

        writer.ingest_unit(
            bank,
            RawUnit("U1", "User: 我平时上午 9:30 上班。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "soft_preference",
                        "entity": "work",
                        "slot": "上班时间",
                        "value": "09:30",
                        "proposition": "用户平时上午 9:30 上班",
                    }
                ],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("U2", "User: 每天最多安排 2 个会。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "work",
                        "slot": "会议次数上限",
                        "value": "max_2_per_day",
                        "proposition": "用户每天最多安排 2 个会",
                    }
                ],
            },
        )
        # ZERO false conflicts between orthogonal attributes!
        self.assertFalse(any(e.relation == "CONFLICT" for e in bank.scope_edges))

        # True contradiction on the SAME functional slot (`work_start_time` vs `上班时间`) DOES conflict!
        writer.ingest_unit(
            bank,
            RawUnit("U3", "User: 我平时上午 11:00 才上班。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "soft_preference",
                        "entity": "work",
                        "slot": "work_start_time",
                        "value": "11:00",
                        "proposition": "用户平时上午 11:00 才上班",
                    }
                ],
            },
        )
        self.assertEqual(sum(1 for e in bank.scope_edges if e.relation == "CONFLICT"), 1)

        # Generic/empty slots NEVER form bogus cliques
        self.assertEqual(canonicalize_slot(""), "")
        self.assertEqual(canonicalize_slot("general"), "")
        n_edges_before = len(bank.scope_edges)
        writer.ingest_unit(
            bank,
            RawUnit("U4", "User: 喜欢看科幻小说。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{"owner": "self", "rule_kind": "soft_preference", "slot": "general", "value": "scifi", "proposition": "喜欢科幻"}],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("U5", "User: 周末偶尔去爬山。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{"owner": "self", "rule_kind": "soft_preference", "slot": "", "value": "hiking", "proposition": "周末爬山"}],
            },
        )
        self.assertEqual(len(bank.scope_edges), n_edges_before)

    def test_2_narrowing_blocks_stale_raw_text_from_reader(self) -> None:
        # Codex caught: after partial update (NARROWS), old verbatim S14 text leaked into Reader!
        writer, embedder, reranker = self._make_writer(bridge_enabled=False)
        bank = DUDHGBank(domain="task", user_id="u_narrow_raw")

        writer.ingest_unit(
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
                    },
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "network_access",
                        "value": "intranet_only",
                        "proposition": "演示 E 时段仅能访问局域内网",
                        "scope": {"event": "demo_e"},
                        "scope_provenance": "演示 E 时段",
                    },
                ],
            },
        )
        net_aid = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "network_access")
        narrow_atom_condition(
            bank,
            net_aid,
            new_value="intranet_plus_approved_api_p",
            new_proposition="演示 E 时段允许内网及获准访问 API P（其他公网仍未获准）",
            by_source_id="S18",
            reason="API P whitelisted",
        )

        # 1. Unit renderer MUST NOT return stale pre-narrowing raw text!
        rendered, was_partial = resolve_non_collateral_unit_text(bank, "S14")
        self.assertTrue(was_partial)
        self.assertIn("三楼大会议室", rendered)
        self.assertIn("允许内网及获准访问 API P", rendered)
        self.assertNotIn("仅能访问局域内网", rendered)

        # 2. Full assembled Reader context MUST ALSO exclude stale raw wording!
        retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=writer.cfg)
        ret = retriever.retrieve(bank, "演示 E 网络限制和场地是什么？", query_scope={"event": "demo_e"}, arm="arm_4_graph")
        assembled = DecisionBriefingAssembler(cfg=writer.cfg).assemble(bank, ret)
        self.assertIn("三楼大会议室", assembled["context"])
        self.assertIn("允许内网及获准访问 API P", assembled["context"])
        self.assertNotIn("仅能访问局域内网", assembled["context"])

    def test_3_derived_hyperedge_fails_closed_even_without_required_atom_values(self) -> None:
        # Codex caught: if `required_atom_values` was omitted, derived constraint stayed active after NARROWS!
        writer, _, _ = self._make_writer(bridge_enabled=True)
        bank = DUDHGBank(domain="task", user_id="u_fail_closed")

        writer.ingest_unit(
            bank,
            RawUnit("S4", "User: 系统 X 依赖公网 API P。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "fact",
                        "entity": "System X",
                        "slot": "external_dependency",
                        "value": "requires_api_p",
                        "proposition": "系统 X 依赖公网 API P",
                        "anchors": ["System X", "API P"],
                    }
                ],
            },
        )
        writer.ingest_unit(
            bank,
            RawUnit("S11", "User: 演示 E 使用系统 X。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "goal",
                        "entity": "Demo E",
                        "slot": "demo_system",
                        "value": "uses_system_x",
                        "proposition": "演示 E 使用系统 X",
                        "anchors": ["Demo E", "System X"],
                    }
                ],
            },
        )

        # Bridge verifier intentionally OMITS `required_atom_values`!
        def verifier_without_predicates(seed, partners, path_ids):
            all_atoms = [seed] + partners
            slots = {a.slot: a for a in all_atoms}
            if {"network_access", "demo_system", "external_dependency"} <= set(slots):
                return {
                    "entailed": True,
                    "proposition": "演示 E 须准备 API P 离线替代方案",
                    "rule_kind": "hard_constraint",
                    "entity": "Demo E",
                    "slot": "offline_fallback",
                    "value": "require_offline_fallback",
                    "scope": {"event": "demo_e"},
                    "scope_provenance": "演示 E",
                    "logical_premise_ids": [a.atom_id for a in all_atoms],
                    "required_atom_values": {},  # INTENTIONALLY OMITTED!
                    "confidence": 0.90,
                }
            return {"entailed": False}

        res_s14 = writer.ingest_unit(
            bank,
            RawUnit("S14", "User: 演示 E 在三楼大会议室，且仅能访问局域内网。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "venue",
                        "value": "3f_grand_hall",
                        "proposition": "演示 E 在三楼大会议室",
                        "anchors": ["Demo E"],
                    },
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "Demo E",
                        "slot": "network_access",
                        "value": "intranet_only",
                        "proposition": "演示 E 仅能访问局域内网",
                        "anchors": ["Demo E"],
                    },
                ],
            },
            bridge_verifier_fn=verifier_without_predicates,
        )
        derived_nid = res_s14["derived_nodes"][0]
        net_aid = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "network_access")
        venue_aid = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "venue")

        # Confirm composite snapshot (value + proposition + scope) was captured automatically
        h_id = bank.node_to_hyperedges[derived_nid][0]
        self.assertEqual(bank.hyperedges[h_id].required_atom_values, {})
        self.assertIn("v=intranet_only||p=", bank.hyperedges[h_id].premise_value_snapshots[net_aid])

        # Narrow net_aid -> derived hyperedge MUST fail closed (B_h=0, B_v=0, c(v)=0.0)!
        rep = narrow_atom_condition(
            bank,
            net_aid,
            new_value="intranet_plus_approved_api_p",
            new_proposition="演示 E 允许内网及获准 API P",
            by_source_id="S18",
        )
        self.assertIn(derived_nid, rep.retracted_nodes)
        self.assertEqual(bank.hyperedges[h_id].qualified_bit, 0)
        self.assertTrue(bank.hyperedges[h_id].needs_reverification)
        self.assertEqual(bank.nodes[derived_nid].support_bit, 0)
        self.assertEqual(bank.nodes[derived_nid].support_score, 0.0)
        # Sibling atom preserved & single-atom network node updated and still active!
        self.assertEqual(bank.atoms[venue_aid].status, "active")
        net_single_nid = next(
            nid for nid, n in bank.nodes.items() if (not n.derived) and n.slot == "network_access"
        )
        self.assertEqual(bank.nodes[net_single_nid].support_bit, 1)
        self.assertEqual(bank.nodes[net_single_nid].value, "intranet_plus_approved_api_p")

    def test_4_split_quarantine_and_dual_cutoff_pal_loader(self) -> None:
        # Quarantined PAL users (`0000`-`0005`) MUST fail loud in holdout mode!
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": "pal/0002/s1/t1", "user_id": "0002"}],
                benchmark="pal",
                split="holdout",
            )
        # Clean holdout users pass
        assert_split_clean(
            [{"case_id": "pal/0025/s1/t1", "user_id": "0025"}],
            benchmark="pal",
            split="holdout",
        )
        # Quarantined PersonaMem-v2 pilot row MUST fail loud in holdout mode!
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": "personamem-v2/benchmark_text/2368", "row_idx": 2368}],
                benchmark="persona",
                split="holdout",
            )

        # Clean PAL holdout partition respects <= 76 unexposed users when 20 prior dev + 0001..0004 exposed
        all_100 = [f"{i:04d}" for i in range(100)]
        prior_dev_20 = ["0000", "0005"] + [f"{i:04d}" for i in range(82, 100)]
        part = compute_clean_pal_holdout_users(all_100, prior_dev_users=prior_dev_20)
        self.assertEqual(len(part["clean_holdout_users"]), 76)
        for uid in PAL_EXPOSED_DEV_USERS:
            self.assertNotIn(uid, part["clean_holdout_users"])

        # Dual cutoff test: strict (< cutoff) vs inclusive (<= cutoff) while always excluding current dialogue
        fake_raw = {
            "0025": {
                "history": [
                    {
                        "sample_id": "h1",
                        "dialogue_timestamp": "2026-01-01 10:00:00",
                        "logs": [{"timestamp": "2026-01-01 09:00:00", "content": "prior log"}],
                        "dialogue": {"turn_1": {"user": {"content": "hello"}, "assistant": {"content": "hi"}}},
                    }
                ],
                "query": [
                    {
                        "sample_id": "q1",
                        "dialogue_timestamp": "2026-01-02 10:00:00",
                        "logs": [
                            {"timestamp": "2026-01-02 09:59:00", "content": "before cutoff"},
                            {"timestamp": "2026-01-02 10:00:00", "content": "exact cutoff log"},
                        ],
                        "dialogue": {"turn_1": {"user": {"content": "LEAKED_CURRENT_DIALOGUE"}}},
                        "topics": {
                            "t1": {
                                "user_query": "plan my day",
                                "implicit_needs": "need",
                                "requirement": "req",
                            }
                        },
                    }
                ],
            }
        }
        strict_cases, _ = build_pal_cases_from_raw(fake_raw, ["0025"], cutoff_mode="strict")
        incl_cases, _ = build_pal_cases_from_raw(fake_raw, ["0025"], cutoff_mode="inclusive")
        strict_txt = "\n".join(u["text"] for u in strict_cases[0]["history_units"])
        incl_txt = "\n".join(u["text"] for u in incl_cases[0]["history_units"])
        self.assertIn("before cutoff", strict_txt)
        self.assertNotIn("exact cutoff log", strict_txt)
        self.assertIn("exact cutoff log", incl_txt)
        self.assertNotIn("LEAKED_CURRENT_DIALOGUE", strict_txt)
        self.assertNotIn("LEAKED_CURRENT_DIALOGUE", incl_txt)

    def test_5_end_to_end_runner_same_pool_scoring_and_truncation_guard(self) -> None:
        cases = [
            {
                "case_id": "personamem-v2/benchmark_text/9999",
                "row_idx": 9999,
                "domain": "persona",
                "query": "Recommend a hotel for my solo business trip to Hangzhou.",
                "options": {
                    "A": "Express budget hotel near Hangzhou East HSR station.",
                    "B": "Luxury lakeside resort with huge garden.",
                    "C": "Mountain camping tent.",
                    "D": "Beachfront villa.",
                },
                "history_units": [
                    {
                        "source_id": "U000",
                        "text": "User: On solo business trips to Hangzhou, I prefer express budget hotels near the HSR station.",
                        "structured_override": {
                            "interaction_type": "user_self_sharing",
                            "atoms": [
                                {
                                    "owner": "self",
                                    "rule_kind": "soft_preference",
                                    "entity": "Hangzhou hotel",
                                    "slot": "hotel_choice",
                                    "value": "near_hsr_express",
                                    "proposition": "User prefers express budget hotels near Hangzhou HSR station for business trips.",
                                    "scope": {"trip_type": "business"},
                                    "scope_provenance": "solo business trips",
                                }
                            ],
                        },
                    }
                ],
            }
        ]
        gold_map = {"personamem-v2/benchmark_text/9999": {"gold_letter": "A"}}

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            cache_dir = Path(tmp) / "banks"
            summary = run_benchmark_suite(
                cases,
                arms=["query_only", "full_context", "bm25_rag", "raw_rag", "3b_group", "arm_4_graph"],
                out_dir=out_dir,
                bank_cache_dir=cache_dir,
                backend="offline",
                task_mode="mcq",
                benchmark="persona",
                split="holdout",
                gold_map=gold_map,
                context_window=8192,
                max_gen_tokens=256,
                strict_token_check=True,
                allow_diagnostic_overrides=True,
            )
            self.assertEqual(summary["n_cases"], 1)
            for arm in ("query_only", "full_context", "bm25_rag", "raw_rag", "3b_group", "arm_4_graph"):
                self.assertIn(arm, summary["arms"])
                self.assertTrue((out_dir / f"predictions_{arm}.jsonl").exists())
                self.assertIsNotNone(summary["arms"][arm]["mcq_accuracy"])
                self.assertEqual(summary["arms"][arm]["truncation_violations"], 0)
            # True same-pool guarantee verified by real content hash + identical seeds!
            self.assertTrue(summary["arms"]["3b_group"]["same_pool_verified"])
            self.assertTrue(summary["arms"]["arm_4_graph"]["same_pool_verified"])

            # Fail-loud silent-truncation guard test!
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases,
                    arms=["full_context"],
                    out_dir=Path(tmp) / "run_trunc",
                    backend="offline",
                    task_mode="mcq",
                    benchmark="persona",
                    split="holdout",
                    context_window=30,
                    max_gen_tokens=20,
                    strict_token_check=True,
                    allow_diagnostic_overrides=True,
                )


if __name__ == "__main__":
    unittest.main()
