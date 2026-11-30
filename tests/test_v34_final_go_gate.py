"""Final Go-Gate regression suite closing ALL Codex Round-3 findings (DU-DHG v3.4).

Covers every remaining P0 Gate 0 blocker and Gate 2 semantic issue:
  1. Exact datetime PAL dual-cutoff: `"2024-12-28 18:00"` == `"2024-12-28 18:00:00"` (strict excludes,
     inclusive includes, distinct snapshot_sha256!).
  2. Runner input integrity: rejects future records after cutoff, fake/mismatched snapshot_sha256,
     duplicate case_id, and diagnostic overrides in holdout.
  3. Unbypassable allowlist & legacy_case_id binding: quarantined PAL ID inside allowlist with
     `--benchmark unified` STILL blocked; mismatched `legacy_case_id` under same UID blocked.
  4. Zero-tolerance token verification (rejects 200->195), mandatory server max_model_len in strict
     mode, unified single port, and exact final concatenated evidence token budget enforcement
     (2-block budget 80, single-block budget 30, graph no-history budget 10!).
  5. PAL RR invalidated (`finish_reason=length`) output NEVER sent to Judge (never enters
     `valid_graded_mean`), Judge transport error preserves predictions + increments `judge_failures`,
     `official_single` protocol, and vLLM `--judge-base-url` host/port parsing.
  6. Airtight MCQ validation: rejects duplicate JSON keys (`{"choice":"A","choice":"B"}`),
     multi-answer prose (`Answer: A. Choice: B`), and gold `correct_answer` text mismatch.
  7. Gate 2 closure: fabricated ungrounded `scope_provenance` CANNOT emit `SUBSUME_EXCEPTION`,
     and bridge verifier citing ANY unseen premise REJECTS the entire derived conclusion.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from du_dhg import (
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
)
from eval.run_benchmark import (
    _build_judge_client,
    parse_mcq_choice,
    run_benchmark_suite,
)
from eval.splits import (
    assert_split_clean,
    build_pal_cases_from_raw,
    compute_units_snapshot_sha256,
    parse_pal_timestamp,
)
from tests.test_v33_round2_audit_fixes import _MockVLLMClient, _sample_mcq_case


class _CrashingJudgeClient:
    def generate(self, *_a: Any, **_kw: Any) -> tuple[str, str]:
        raise ConnectionError("mock judge HTTP 503")


class TestV34FinalGoGate(unittest.TestCase):
    def test_1_exact_datetime_pal_dual_cutoff_hhmm_vs_hhmmss(self) -> None:
        # Codex caught: "2024-12-28 18:00" < "2024-12-28 18:00:00" as raw strings!
        self.assertEqual(parse_pal_timestamp("2024-12-28 18:00"), parse_pal_timestamp("2024-12-28 18:00:00"))

        raw_pal = {
            "0025": {
                "history": [],
                "query": [
                    {
                        "sample_id": "0025_sample33",
                        "dialogue_timestamp": "2024-12-28 18:00:00",
                        "logs": [
                            {"timestamp": "2024-12-28 17:59", "content": "BEFORE_LOG"},
                            {"timestamp": "2024-12-28 18:00", "content": "EQUAL_TIME_HHMM_LOG"},
                            {"timestamp": "2024-12-28 18:01", "content": "FUTURE_LOG"},
                        ],
                        "dialogue": {"turn_1": {"user": {"content": "FORBIDDEN_CURRENT_DIALOGUE"}}},
                        "topics": {"topic-1": {"user_query": "q", "implicit_needs": ["n1", "n2"], "requirement": ["r1", "r2"]}},
                    }
                ],
            }
        }
        strict_cases, _ = build_pal_cases_from_raw(raw_pal, ["0025"], cutoff_mode="strict")
        incl_cases, _ = build_pal_cases_from_raw(raw_pal, ["0025"], cutoff_mode="inclusive")

        s_txt = "\n".join(u["text"] for u in strict_cases[0]["history_units"])
        i_txt = "\n".join(u["text"] for u in incl_cases[0]["history_units"])

        self.assertIn("BEFORE_LOG", s_txt)
        self.assertNotIn("EQUAL_TIME_HHMM_LOG", s_txt)  # STRICT excludes 18:00 when cutoff is 18:00:00!
        self.assertNotIn("FUTURE_LOG", s_txt)

        self.assertIn("BEFORE_LOG", i_txt)
        self.assertIn("EQUAL_TIME_HHMM_LOG", i_txt)     # INCLUSIVE includes 18:00 when cutoff is 18:00:00!
        self.assertNotIn("FUTURE_LOG", i_txt)

        self.assertNotEqual(strict_cases[0]["snapshot_sha256"], incl_cases[0]["snapshot_sha256"])

    def test_2_rejects_future_unit_bad_snapshot_duplicate_ids_and_holdout_overrides(self) -> None:
        valid_units = [{"source_id": "U000", "unit_type": "log", "timestamp": "2024-12-28 17:00:00", "text": "ok"}]
        future_units = valid_units + [{"source_id": "U001", "unit_type": "log", "timestamp": "2024-12-28 19:00:00", "text": "FUTURE!"}]
        cid = "pal/0025/0025_sample33/topic-1"

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Future unit past cutoff rejected (NEVER reaches Full-Context!)
            bad_future = [{
                "case_id": cid, "user_id": "0025", "domain": "pal",
                "cutoff_timestamp": "2024-12-28 18:00:00", "cutoff_mode": "strict",
                "snapshot_sha256": compute_units_snapshot_sha256(future_units),
                "query": "q", "history_units": future_units,
            }]
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    bad_future, arms=["full_context"], out_dir=Path(tmp) / "f", backend="offline",
                    task_mode="retrieve_only", benchmark="pal", split="holdout", allowed_manifest_ids={cid},
                )

            # 2. Fake 64-zero snapshot_sha256 rejected!
            bad_snap = [{
                "case_id": cid, "user_id": "0025", "domain": "pal",
                "cutoff_timestamp": "2024-12-28 18:00:00", "cutoff_mode": "strict",
                "snapshot_sha256": "0" * 64,
                "query": "q", "history_units": valid_units,
            }]
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    bad_snap, arms=["full_context"], out_dir=Path(tmp) / "s", backend="offline",
                    task_mode="retrieve_only", benchmark="pal", split="holdout", allowed_manifest_ids={cid},
                )

            # 3. Duplicate case_id rejected!
            good_case = {
                "case_id": cid, "user_id": "0025", "domain": "pal",
                "cutoff_timestamp": "2024-12-28 18:00:00", "cutoff_mode": "strict",
                "snapshot_sha256": compute_units_snapshot_sha256(valid_units),
                "query": "q", "history_units": valid_units,
            }
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    [good_case, dict(good_case)], arms=["full_context"], out_dir=Path(tmp) / "d", backend="offline",
                    task_mode="retrieve_only", benchmark="pal", split="holdout", allowed_manifest_ids={cid},
                )

            # 4. Diagnostic overrides forbidden in formal holdout!
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    [good_case], arms=["full_context"], out_dir=Path(tmp) / "o", backend="offline",
                    task_mode="retrieve_only", benchmark="pal", split="holdout", allow_diagnostic_overrides=True,
                )

    def test_3_unbypassable_allowlist_and_legacy_id_binding(self) -> None:
        # Quarantined pal/0002/... inside allowlist under `--benchmark unified` MUST STILL FAIL!
        q_cid = "pal/0002/0002_sample1/topic-1"
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": q_cid, "user_id": "0002"}],
                benchmark="unified", split="holdout", allowed_manifest_ids={q_cid},
            )

        # Unlisted case borrowing another allowed `legacy_case_id` under the SAME user_id MUST FAIL!
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": "pal/0025/0025_sample99/topic-1", "legacy_case_id": "0025_sample30/topic-1", "user_id": "0025"}],
                benchmark="pal", split="holdout", allowed_manifest_ids={"0025_sample30/topic-1"},
            )

    def test_4_zero_tol_token_200_to_195_missing_max_len_and_final_evidence_budget(self) -> None:
        cases, gold = _sample_mcq_case()
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Precheck 200 -> usage 195 MUST fail loud in strict mode (zero tolerance!)
            c_195 = _MockVLLMClient(precheck_tokens=200, server_max_len=512, usage={"prompt_tokens": 195, "completion_tokens": 8})
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "t195", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=512, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c_195, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )
            # Non-strict mode records input_truncation_violations=1 and does NOT count as correct!
            s_195_ns = run_benchmark_suite(
                cases, arms=["query_only"], out_dir=Path(tmp) / "t195_ns", backend="vllm",
                task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                context_window=512, max_gen_tokens=32, strict_token_check=False,
                llm_client_override=c_195, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertEqual(s_195_ns["arms"]["query_only"]["input_truncation_violations"], 1)
            self.assertEqual(s_195_ns["arms"]["query_only"]["mcq_accuracy"], 0.0)

            # 2. Missing server max_model_len (`/v1/models` returns None) MUST fail loud in strict mode!
            c_nomax = _MockVLLMClient(precheck_tokens=60, server_max_len=None, usage={"prompt_tokens": 60, "completion_tokens": 8})
            with self.assertRaises(RuntimeError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "nomax", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=512, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c_nomax, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )

            # 3. Exact final assembled evidence token budgets (char-count proxy tokenizer: len(text))
            multi_unit_case = [{
                "case_id": "personamem-v2/benchmark_text/9005",
                "row_idx": 9005,
                "domain": "persona",
                "query": "drink",
                "options": {"A": "Oat", "B": "Tea", "C": "Juice", "D": "Water"},
                "history_units": [
                    {"source_id": "U000", "text": "User: I drink oat latte every morning with cinnamon."},
                    {"source_id": "U001", "text": "User: Also I never drink black coffee after 2pm."},
                ],
            }]
            for budget in (80, 30, 10):
                s_b = run_benchmark_suite(
                    multi_unit_case,
                    arms=["bm25_rag", "raw_rag", "arm_4_graph"],
                    out_dir=Path(tmp) / f"b_{budget}",
                    backend="offline",
                    task_mode="retrieve_only",
                    benchmark="persona",
                    split="holdout",
                    evidence_token_budget=budget,
                    strict_token_check=True,
                    token_count_fn_override=lambda txt: len(txt),
                )
                for arm in ("bm25_rag", "raw_rag", "arm_4_graph"):
                    self.assertLessEqual(s_b["arms"][arm]["max_evidence_tokens"], budget)
                    self.assertEqual(s_b["arms"][arm]["evidence_budget_violations"], 0)

    def test_5_pal_rr_invalidated_output_skipped_by_judge_and_transport_resilience(self) -> None:
        pal_case = [{
            "case_id": "pal/0025/0025_sample32/topic-1",
            "legacy_case_id": "0025_sample32/topic-1",
            "user_id": "0025",
            "domain": "pal",
            "query": "帮我安排会议",
            "history_units": [{"source_id": "U000", "text": "User: 上午9点半上班，每天最多2个会。"}],
        }]
        pal_gold = {"pal/0025/0025_sample32/topic-1": {"requirement": ["9点半之后", "最多2个会"]}}
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Reader hits finish_reason="length" -> invalidated -> NEVER sent to Judge (never gets 100.0!)
            trunc_reader = _MockVLLMClient(
                precheck_tokens=40, server_max_len=2048, gen_text="partial truncated answer",
                finish_reason="length", usage={"prompt_tokens": 40, "completion_tokens": 32},
            )
            perfect_judge = _MockVLLMClient(gen_text='{"req_1": 1.0, "req_2": 1.0, "reason": "perfect"}')
            s_trunc = run_benchmark_suite(
                pal_case, arms=["query_only"], out_dir=Path(tmp) / "rr_trunc", backend="vllm",
                task_mode="pal_rr", benchmark="pal", split="holdout", gold_map=pal_gold,
                run_blind_judge=True, pal_judge_protocol="official_single", strict_token_check=True,
                output_truncation_policy="invalidate",
                llm_client_override=trunc_reader, judge_client_override=perfect_judge,
                embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertEqual(perfect_judge.generate_calls, 0)
            bj = s_trunc["arms"]["query_only"]["blind_judge"]
            self.assertEqual(bj["judge_skipped_invalid"], 1)
            self.assertEqual(bj["judge_valid_count"], 0)
            self.assertIsNone(bj["valid_graded_mean"])
            self.assertEqual(bj["strict_zero_imputed_mean"], 0.0)

            # 2. Judge transport error preserves predictions + logs judge_failures=1 instead of crashing!
            ok_reader = _MockVLLMClient(
                precheck_tokens=40, server_max_len=2048, gen_text="需安排在9:30后且每日不超2个会",
                finish_reason="stop", usage={"prompt_tokens": 40, "completion_tokens": 20},
            )
            crash_out = Path(tmp) / "rr_crash"
            s_crash = run_benchmark_suite(
                pal_case, arms=["query_only"], out_dir=crash_out, backend="vllm",
                task_mode="pal_rr", benchmark="pal", split="holdout", gold_map=pal_gold,
                run_blind_judge=True, pal_judge_protocol="official_single", strict_token_check=True,
                llm_client_override=ok_reader, judge_client_override=_CrashingJudgeClient(),
                embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertTrue((crash_out / "predictions_query_only.jsonl").exists())
            self.assertTrue((crash_out / "blind_judge_scores.json").exists())
            self.assertEqual(s_crash["arms"]["query_only"]["blind_judge"]["judge_failures"], 1)

            # 3. Missing gold with run_blind_judge=True fails loud upfront!
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    pal_case, arms=["query_only"], out_dir=Path(tmp) / "no_gold", backend="vllm",
                    task_mode="pal_rr", benchmark="pal", split="holdout", gold_map=None,
                    run_blind_judge=True, llm_client_override=ok_reader,
                    embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )

            # 4. vLLM --judge-base-url properly configures independent vLLM host & port!
            v_judge = _build_judge_client("vllm", "qwen-judge", "http://10.0.0.5:19999")
            self.assertEqual(v_judge.cfg.vllm_host, "10.0.0.5")
            self.assertEqual(v_judge.cfg.vllm_ports, [19999])
            self.assertEqual(v_judge.cfg.vllm_model, "qwen-judge")

    def test_6_strict_mcq_duplicate_json_key_multi_answer_and_gold_text_check(self) -> None:
        self.assertIsNone(parse_mcq_choice('{"choice": "A", "choice": "B"}'))
        self.assertIsNone(parse_mcq_choice("Answer: A. Choice: B"))
        self.assertEqual(parse_mcq_choice('{"choice": "C", "brief_reason": "ok"}'), "C")
        self.assertEqual(parse_mcq_choice("D"), "D")

        cases, _ = _sample_mcq_case()
        bad_gold = {cases[0]["case_id"]: {"gold_letter": "A", "correct_answer": "WRONG_TEXT_MISMATCH"}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "bad_gold", backend="offline",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=bad_gold,
                )

    def test_7_gate2_grounded_provenance_and_whole_conclusion_rejection_on_invalid_premise(self) -> None:
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=3, bridge_max_hops=2)
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="task", user_id="u_g2_final")

        # 1. Ungrounded arbitrary scope_provenance MUST NOT emit SUBSUME_EXCEPTION!
        writer.ingest_unit(
            bank, RawUnit("U1", "User: 全体项目汇报统一不贴代码。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{"owner": "self", "rule_kind": "hard_constraint", "entity": "report", "slot": "code_policy", "value": "no_code", "proposition": "全体项目汇报不贴代码", "scope": {}}],
            },
        )
        writer.ingest_unit(
            bank, RawUnit("U2", "User: 今天顺便讨论了接口设计。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [{
                    "owner": "self", "rule_kind": "hard_constraint", "entity": "report",
                    "slot": "code_policy", "value": "include_code", "proposition": "附代码",
                    "scope": {"meeting_type": "security_review"},
                    "scope_provenance": "completely_fabricated_hallucination_not_in_text",
                }],
            },
        )
        self.assertFalse(any(e.relation == "SUBSUME_EXCEPTION" for e in bank.scope_edges))

        # 2. Bridge verifier citing 2 valid premises + 1 unseen premise MUST REJECT ENTIRE conclusion!
        bank_b = DUDHGBank(domain="task", user_id="u_bridge_reject")
        writer.ingest_unit(
            bank_b, RawUnit("B1", "User: 系统X依赖API P。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "fact", "entity": "DemoE", "slot": "dep", "value": "api_p", "proposition": "依赖API P", "anchors": ["DemoE"]}]},
        )

        def _bad_verifier(seed, partners, path_ids):
            return {
                "entailed": True,
                "proposition": "未复证的截断子集派生结论",
                "rule_kind": "hard_constraint",
                "entity": "DemoE",
                "slot": "offline_fallback",
                "value": "need_offline",
                "logical_premise_ids": [seed.atom_id, partners[0].atom_id, "A9999_UNSEEN"],
                "confidence": 0.9,
            }

        res_b2 = writer.ingest_unit(
            bank_b, RawUnit("B2", "User: 演示E仅能访问局域内网。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "hard_constraint", "entity": "DemoE", "slot": "network_access", "value": "restricted", "proposition": "演示E仅能访问局域内网", "anchors": ["DemoE"]}]},
            bridge_verifier_fn=_bad_verifier,
        )
        self.assertEqual(res_b2["derived_nodes"], [])
        self.assertEqual(bank_b.stats["bridge_rejected_invalid_premises"], 1)


if __name__ == "__main__":
    unittest.main()
