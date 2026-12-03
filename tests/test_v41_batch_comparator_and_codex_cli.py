"""Unit tests for DU-DHG v4.1: 1-to-M Batched Decomposed Comparator, CodexCLIClient,
Local Zero-GPU Retriever Mode, and Real-History Counterfactual Surgery Builder.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from du_dhg import (
    CodexCLIClient,
    ConditionalNode,
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    map_decomposed_verdict_to_action,
    parse_codex_jsonl_output,
)
from eval.build_real_dynamic_bench import build_real_dynamic_benchmark
from eval.run_benchmark import run_benchmark_suite


class TestV41BatchComparatorAndCodexCLI(unittest.TestCase):
    def test_1_batched_decomposed_comparator_cuts_calls_and_enforces_provenance(self) -> None:
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        cfg = DUDHGConfig(
            bridge_enabled=False,
            use_semantic_scope_comparator=True,
            scope_comparator_use_batch=True,
            scope_comparator_batch_size=8,
            scope_recall_top_m=8,
        )
        llm_calls: list[str] = []

        def _fake_llm(prompt: str, *, system: str | None = None, **_kw: Any) -> tuple[str, str]:
            llm_calls.append(prompt)
            # Only compare against the work-start rule when NEW_RULE is about workday start (11:00);
            # omit orthogonal bedtime/wake/meeting peers!
            target_pid = ""
            if "11:00" in prompt:
                for line in prompt.splitlines():
                    if "9:30" in line and line.strip().startswith("- C"):
                        target_pid = line.strip().split()[1].rstrip(":")
                        break
            if target_pid:
                return (
                    json.dumps(
                        {
                            "comparisons": [
                                {
                                    "peer_id": target_pid,
                                    "same_decision_dimension": True,
                                    "scope_relation": "EQUAL",
                                    "value_relation": "CONFLICTING",
                                    "explicit_override": False,
                                    "reason": "Conflicting daily work start times under same global scope.",
                                }
                            ]
                        }
                    ),
                    "stop",
                )
            return (json.dumps({"comparisons": []}), "stop")

        writer = DUDHGWriter(
            generate_fn=_fake_llm,
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="batch_cmp_test", user_id="u_batch")

        # Insert 4 existing nodes under shared entity `daily_schedule`
        fixtures = [
            ("U1", "work_start", "09:30", "User starts work at 9:30 AM"),
            ("U2", "meeting_limit", "2", "User allows at most 2 meetings per day"),
            ("U3", "bedtime", "22:00", "User goes to bed at 22:00"),
            ("U4", "wake_time", "07:00", "User wakes up at 07:00"),
        ]
        for sid, slot, val, prop in fixtures:
            writer.ingest_unit(
                bank,
                RawUnit(sid, f"User: {prop}."),
                structured_override={
                    "interaction_type": "user_self_sharing",
                    "atoms": [
                        {
                            "owner": "self",
                            "rule_kind": "soft_preference",
                            "entity": "daily_schedule",
                            "slot": slot,
                            "value": val,
                            "proposition": prop,
                            "anchors": ["daily_schedule"],
                        }
                    ],
                },
            )

        calls_before = len(llm_calls)
        # Ingest 5th rule conflicting ONLY with work_start -> should compare all 4 peers in ONE single LLM call!
        writer.ingest_unit(
            bank,
            RawUnit("U5", "User: My workday begins at 11:00 AM."),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "soft_preference",
                        "entity": "daily_schedule",
                        "slot": "workday_begin",
                        "value": "11:00",
                        "proposition": "User workday begins at 11:00 AM",
                        "anchors": ["daily_schedule"],
                    }
                ],
            },
        )
        # Exactly 1 batched LLM call compared against all 4 recalled peers (4x compression!)
        self.assertEqual(len(llm_calls) - calls_before, 1)
        self.assertEqual(sum(1 for e in bank.scope_edges if e.relation == "CONFLICT"), 1)
        self.assertGreaterEqual(bank.stats["scope_pairs_orthogonal"], 3)

        # Verify grounded provenance enforcement inside deterministic Python Scope Algebra!
        unverified_child = ConditionalNode(
            node_id="N_NEW",
            proposition="Attach auth code in security review",
            rule_kind="hard_constraint",
            owner="self",
            owner_name="user",
            entity="report",
            slot="code_policy",
            value="attach_code",
            scope={"meeting_type": "security_review"},
            scope_provenance="",
            scope_provenance_verified=False,
        )
        parent = ConditionalNode(
            node_id="N_OLD",
            proposition="No code in general reports",
            rule_kind="hard_constraint",
            owner="self",
            owner_name="user",
            entity="report",
            slot="code_policy",
            value="no_code",
            scope={},
            scope_provenance="",
            scope_provenance_verified=True,
        )
        act_sub, _, _, _ = map_decomposed_verdict_to_action(
            parent,
            unverified_child,
            {
                "same_decision_dimension": True,
                "scope_relation": "OLD_SUBSUMES_NEW",
                "value_relation": "CONFLICTING",
            },
        )
        self.assertEqual(act_sub, "OVERLAP_COEXIST")  # Downgraded because child provenance unverified!

        unverified_child.scope_provenance = "security review"
        unverified_child.scope_provenance_verified = True
        act_sub_ok, src_id, dst_id, _ = map_decomposed_verdict_to_action(
            parent,
            unverified_child,
            {
                "same_decision_dimension": True,
                "scope_relation": "OLD_SUBSUMES_NEW",
                "value_relation": "CONFLICTING",
            },
        )
        self.assertEqual(act_sub_ok, "SUBSUME_EXCEPTION")
        self.assertEqual((src_id, dst_id), ("N_OLD", "N_NEW"))

    def test_2_codex_cli_jsonl_parsing_and_fail_fast(self) -> None:
        sample_stdout = "\n".join(
            [
                '{"type":"thread.started","thread_id":"t-1"}',
                '{"type":"turn.started"}',
                '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"{\\"choice\\": \\"B\\"}"}}',
                '{"type":"turn.completed","usage":{"input_tokens":1234,"cached_input_tokens":400,"output_tokens":18}}',
            ]
        )
        text, usage, err = parse_codex_jsonl_output(sample_stdout)
        self.assertIsNone(err)
        self.assertEqual(text, '{"choice": "B"}')
        self.assertEqual(usage["prompt_tokens"], 1234)
        self.assertEqual(usage["completion_tokens"], 18)
        self.assertEqual(usage["total_tokens"], 1252)
        self.assertEqual(usage["cached_input_tokens"], 400)

        seen_cmds: list[list[str]] = []

        def _mock_runner(cmd: list[str], stdin_data: str, timeout: int) -> tuple[int, str, str]:
            del stdin_data, timeout
            seen_cmds.append(cmd)
            return 0, sample_stdout, ""

        cfg = DUDHGConfig(codex_bin="/bin/sh", codex_model=None, codex_reasoning_effort="low")
        cli = CodexCLIClient(cfg, runner_fn=_mock_runner)
        out_txt, finish, u = cli.generate_with_usage("Pick best option", system="Be concise", json_mode=True)
        self.assertEqual(out_txt, '{"choice": "B"}')
        self.assertEqual(finish, "stop")
        self.assertEqual(u["prompt_tokens"], 1234)
        self.assertEqual(cli.total_calls, 1)
        self.assertNotIn("-m", seen_cmds[0])
        self.assertIn("--ephemeral", seen_cmds[0])
        self.assertIn("--json", seen_cmds[0])

        # Non-retryable model_not_found must fail immediately in 1 attempt (not retry 3x!)
        fail_attempts = [0]

        def _fail_model_runner(cmd: list[str], stdin_data: str, timeout: int) -> tuple[int, str, str]:
            del cmd, stdin_data, timeout
            fail_attempts[0] += 1
            err_jsonl = '{"type":"turn.failed","error":{"message":"model_not_found: 6.2-sol not supported"}}'
            return 1, err_jsonl, ""

        cfg_bad = DUDHGConfig(codex_bin="/bin/sh", codex_model="6.2-sol")
        cli_bad = CodexCLIClient(cfg_bad, runner_fn=_fail_model_runner, max_retries=3)
        with self.assertRaises(RuntimeError):
            cli_bad.generate("hi")
        self.assertEqual(fail_attempts[0], 1)

    def test_3_run_benchmark_codex_cli_local_retriever_and_telemetry(self) -> None:
        def _mock_runner(cmd: list[str], stdin_data: str, timeout: int) -> tuple[int, str, str]:
            del cmd, timeout
            if "Session Window" in stdin_data:
                msg = json.dumps(
                    {
                        "units": [
                            {
                                "raw_id": "U0",
                                "interaction_type": "user_self_sharing",
                                "atoms": [
                                    {
                                        "owner": "self",
                                        "rule_kind": "hard_constraint",
                                        "entity": "diet",
                                        "slot": "allergy",
                                        "value": "no_shellfish",
                                        "proposition": "User is severely allergic to shellfish",
                                        "anchors": ["diet", "shellfish"],
                                    }
                                ],
                                "state_edges": [],
                            },
                            {
                                "raw_id": "U2",
                                "interaction_type": "user_self_sharing",
                                "atoms": [
                                    {
                                        "owner": "self",
                                        "rule_kind": "soft_preference",
                                        "entity": "diet",
                                        "slot": "drink",
                                        "value": "oat_latte",
                                        "proposition": "User prefers oat latte",
                                        "anchors": ["diet", "coffee"],
                                    }
                                ],
                                "state_edges": [],
                            },
                        ]
                    }
                )
            elif "EXISTING_RULES" in stdin_data:
                msg = json.dumps({"comparisons": []})
            elif "Candidate Premise Atoms" in stdin_data:
                msg = json.dumps({"entailed": False})
            else:
                msg = json.dumps({"choice": "B", "brief_reason": "Avoid shellfish and offer oat latte."})
            stdout = "\n".join(
                [
                    json.dumps({"type": "item.completed", "item": {"id": "m0", "type": "agent_message", "text": msg}}),
                    json.dumps({"type": "turn.completed", "usage": {"input_tokens": 500, "output_tokens": 40}}),
                ]
            )
            return 0, stdout, ""

        cfg = DUDHGConfig(
            codex_bin="/bin/sh",
            bridge_enabled=False,
            use_semantic_scope_comparator=True,
            session_batch_max_chars=8000,
        )
        cli = CodexCLIClient(cfg, runner_fn=_mock_runner)

        cases = [
            {
                "case_id": "dev/codex_smoke_0",
                "user_id": "u0",
                "domain": "persona",
                "query": "Suggest a lunch menu item for me.",
                "options": {
                    "A": "Shrimp risotto",
                    "B": "Grilled chicken salad with an oat latte",
                    "C": "Crab bisque",
                    "D": "Lobster roll",
                },
                "history_units": [
                    {"source_id": "U0", "text": "User: I am severely allergic to shellfish."},
                    {"source_id": "U1", "text": "User: What's the weather like today?"},
                    {"source_id": "U2", "text": "User: I love drinking oat latte."},
                ],
            }
        ]
        gold = {"dev/codex_smoke_0": {"gold_letter": "B", "correct_answer": "Grilled chicken salad with an oat latte"}}

        with tempfile.TemporaryDirectory() as td:
            summary = run_benchmark_suite(
                cases,
                arms=["bm25_rag", "3b_group", "arm_4_graph"],
                out_dir=Path(td),
                backend="codex_cli",
                retriever_backend="local",
                task_mode="mcq",
                benchmark="unified",
                split="dev",
                ingest_mode="session",
                use_semantic_comparator=True,
                gold_map=gold,
                cfg_override=cfg,
                llm_client_override=cli,
            )
            self.assertEqual(summary["retriever_backend"], "local")
            self.assertEqual(summary["arms"]["arm_4_graph"]["mcq_accuracy"], 1.0)
            self.assertEqual(summary["v4_telemetry"]["total_writer_llm_calls"], 1)
            self.assertEqual(summary["v4_telemetry"]["writer_call_compression_ratio"], 3.0)
            self.assertEqual(summary["v4_telemetry"]["total_comparator_llm_calls"], 1)
            self.assertEqual(summary["v4_telemetry"]["orthogonal_filter_rate"], 1.0)

    def test_4_real_dynamic_benchmark_builder_offline_integrity(self) -> None:
        base_cases = [
            {
                "case_id": f"base_{i}",
                "speaker_name": "Alex",
                "history_units": [
                    {"source_id": f"H{k:02d}", "text": f"User: Everyday chat turn {k} about hobbies."}
                    for k in range(10)
                ],
            }
            for i in range(4)
        ]
        visible, gold = build_real_dynamic_benchmark(base_cases, llm_client=None)
        # 3 (class1) + 1 (class2) + 2 (class3) + 2 (class4) = 8 paired queries
        self.assertEqual(len(visible), 8)
        self.assertEqual(len(gold), 8)
        for c in visible:
            self.assertIn(c["case_id"], gold)
            self.assertTrue(c["snapshot_sha256"])
            self.assertGreater(len(c["history_units"]), 10)
            # Zero hidden gold fields in visible cases
            self.assertNotIn("must_honor", c)
            self.assertNotIn("must_avoid", c)

    def test_5_behavioral_log_distillation_hint_and_cache_key_isolation(self) -> None:
        from du_dhg.prompts import BEHAVIORAL_LOG_DISTILL_HINT
        from eval.run_benchmark import _compute_cache_key_sha256

        seen_prompts: list[str] = []

        def _fake_gen(prompt: str, **_: object) -> tuple[str, str]:
            seen_prompts.append(prompt)
            return json.dumps({"units": []}), "stop"

        cfg = DUDHGConfig(bridge_enabled=False, use_semantic_scope_comparator=False)
        writer = DUDHGWriter(
            cfg=cfg,
            generate_fn=_fake_gen,
            embed_fn=LocalHashEmbedder().embed,
            rerank_fn=LocalBM25Reranker().rerank,
        )
        # Dialogue-only session must NOT inject behavioral-log distillation policy
        writer.ingest_session(
            DUDHGBank(domain="persona", user_id="u_dlg"),
            [RawUnit(source_id="U0", text="User: I like tea.", unit_type="dialogue")],
        )
        self.assertNotIn("DENSE BEHAVIORAL-LOG DISTILLATION POLICY", seen_prompts[-1])

        # Behavioral-log session MUST inject distillation policy
        writer.ingest_session(
            DUDHGBank(domain="pal", user_id="u_log"),
            [RawUnit(source_id="U0", text="行为日志: [09:00] 买水", unit_type="log")],
        )
        self.assertIn(BEHAVIORAL_LOG_DISTILL_HINT[:40], seen_prompts[-1])

        # Cache key differs between dialogue and log unit types
        case = {"case_id": "c0", "user_id": "u0", "domain": "pal"}
        k_dlg = _compute_cache_key_sha256(
            case, [{"source_id": "U0", "text": "x", "unit_type": "dialogue"}],
            backend="codex_cli", model_id="m", disable_bridge=False, cfg=cfg, retriever_backend="local", ingest_mode="session",
        )
        k_log = _compute_cache_key_sha256(
            case, [{"source_id": "U0", "text": "x", "unit_type": "log"}],
            backend="codex_cli", model_id="m", disable_bridge=False, cfg=cfg, retriever_backend="local", ingest_mode="session",
        )
        self.assertNotEqual(k_dlg, k_log)


if __name__ == "__main__":
    unittest.main()
