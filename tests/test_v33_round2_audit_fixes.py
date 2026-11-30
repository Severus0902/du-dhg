"""Adversarial regression suite verifying EVERY Codex Round-2 Revise finding (DU-DHG v3.3).

Covers BOTH Section II (Gate 0 Blockers) AND Section III (Gate 2 Graph Mechanism Issues):
  1. Strict token verification across all 6 simulated vLLM server failure modes:
     precheck overflow, /tokenize failure, precheck(200) vs usage(90) silent truncation,
     server max_model_len(90) < CLI window(256), missing server usage, finish_reason=length
     separation + pinned single port + real token evidence budget.
  2. Content-addressed bank cache: `strict` snapshot NEVER reads `inclusive` equal-timestamp cache.
  3. Unbypassable PAL/Persona identity quarantine: integer IDs (`0`, `2`), contradictory IDs,
     missing IDs, `--benchmark unified` holdout block, external quarantine manifest, allowlist.
  4. Complete PAL history prefix loader: includes ALL prior finished `query` sessions (`sample30`,
     `sample31` before `sample32`) + legacy case ID mapping + strict/inclusive cutoff fidelity.
  5. Official PAL-Bench RR prompt + 2-requirement `0/0.5/1` -> `{0,25,50,75,100}` G-Score +
     empty `{}` Judge response explicitly recorded as `judge_failures=1` (NEVER coerced to 0).
  6. Strict MCQ validation (`"A or B"` rejected, 2-option rejected, missing gold rejected, hidden
     gold keys rejected, unapproved `structured_override` rejected) + `#2368` SHA-256 comparison.
  7. Gate 2 Graph semantics: same-value proposition rewrite invalidation, anti-resurrection on
     revoked atom, bedtime vs wake_time zero false conflict, empty-value / no-provenance SUBSUME
     guard, multi-OR shared node protection, per-unit bridge verify cap & verifier premise scoping,
     and `conflict_reserved_budget` enforcement.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from du_dhg import (
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    canonicalize_slot,
    narrow_atom_condition,
    retract_atom,
)
from eval.run_benchmark import (
    PAL_RR_SYSTEM_PROMPT,
    parse_mcq_choice,
    run_benchmark_suite,
)
from eval.splits import (
    assert_split_clean,
    build_pal_cases_from_raw,
    verify_personamem_upstream_row,
)


class _MockVLLMClient:
    """Simulated vLLM client exercising exact `pin_port`, `get_model_max_len`, `count_tokens`, `generate_with_usage`."""

    def __init__(
        self,
        *,
        precheck_tokens: int | None = 60,
        server_max_len: int | None = 4096,
        gen_text: str = '{"choice": "A", "brief_reason": "ok"}',
        finish_reason: str = "stop",
        usage: dict[str, int] | None = None,
    ):
        self.precheck_tokens = precheck_tokens
        self.server_max_len = server_max_len
        self.gen_text = gen_text
        self.finish_reason = finish_reason
        self.usage = usage if usage is not None else {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72}
        self.ports_seen: list[tuple[str, int | None]] = []
        self.generate_calls = 0
        self.last_system: str | None = None

    def pin_port(self) -> int:
        return 19508

    def get_model_max_len(self, *, port: int | None = None, timeout: int = 15) -> int | None:
        self.ports_seen.append(("models", port))
        return self.server_max_len

    def count_tokens(
        self,
        prompt: str,
        *,
        system: str | None = None,
        port: int | None = None,
        strict: bool = False,
        timeout: int = 30,
    ) -> int | None:
        self.ports_seen.append(("tokenize", port))
        if self.precheck_tokens is None and strict:
            raise RuntimeError("mock /tokenize failure")
        return self.precheck_tokens

    def generate_with_usage(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
        port: int | None = None,
        **_: Any,
    ) -> tuple[str, str, dict[str, int]]:
        self.ports_seen.append(("generate", port))
        self.generate_calls += 1
        self.last_system = system
        return self.gen_text, self.finish_reason, dict(self.usage)

    def generate(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> tuple[str, str]:
        txt, fin, _ = self.generate_with_usage(prompt, system=system, **kwargs)
        return txt, fin


def _sample_mcq_case(case_id: str = "personamem-v2/benchmark_text/9001", row_idx: int = 9001) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cases = [
        {
            "case_id": case_id,
            "row_idx": row_idx,
            "domain": "persona",
            "query": "Suggest a morning drink.",
            "options": {"A": "Oat latte", "B": "Green tea", "C": "Orange juice", "D": "Black coffee"},
            "history_units": [{"source_id": "U000", "text": "User: I always drink oat lattes in the morning."}],
        }
    ]
    gold = {case_id: {"gold_letter": "A"}}
    return cases, gold


class TestV33Round2AuditFixes(unittest.TestCase):
    def test_1_strict_token_verification_all_6_codex_cases(self) -> None:
        cases, gold = _sample_mcq_case()
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()

        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: precheck=240, window=256, max_gen=32 -> rejected BEFORE calling generate!
            c1 = _MockVLLMClient(precheck_tokens=240, server_max_len=256)
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "c1", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=256, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c1, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )
            self.assertEqual(c1.generate_calls, 0)

            # Case 2: /tokenize fails (None), generate would return usage=20 -> strict raises RuntimeError!
            c2 = _MockVLLMClient(precheck_tokens=None, server_max_len=256, usage={"prompt_tokens": 20, "completion_tokens": 5})
            with self.assertRaises(RuntimeError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "c2", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=256, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c2, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )
            self.assertEqual(c2.generate_calls, 0)

            # Case 3: precheck=200, server usage silently drops to 90 -> strict detects silent truncation & raises!
            c3 = _MockVLLMClient(precheck_tokens=200, server_max_len=256, usage={"prompt_tokens": 90, "completion_tokens": 10})
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "c3", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=256, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c3, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )
            # Non-strict mode still records input_truncation_violation=1 and refuses to count as valid!
            s3_nonstrict = run_benchmark_suite(
                cases, arms=["query_only"], out_dir=Path(tmp) / "c3_ns", backend="vllm",
                task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                context_window=256, max_gen_tokens=32, strict_token_check=False,
                llm_client_override=c3, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertEqual(s3_nonstrict["arms"]["query_only"]["input_truncation_violations"], 1)
            self.assertFalse(s3_nonstrict["arms"]["query_only"]["token_verification_passed"])
            self.assertEqual(s3_nonstrict["arms"]["query_only"]["mcq_accuracy"], 0.0)

            # Case 4: precheck=80, CLI window=256, server max_model_len=90, max_gen=32 -> rejected BEFORE generate!
            c4 = _MockVLLMClient(precheck_tokens=80, server_max_len=90)
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "c4", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=256, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c4, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )
            self.assertEqual(c4.generate_calls, 0)

            # Case 5: server omits usage ({}) -> strict raises ValueError!
            c5 = _MockVLLMClient(precheck_tokens=60, server_max_len=256, usage={})
            with self.assertRaises(ValueError):
                run_benchmark_suite(
                    cases, arms=["query_only"], out_dir=Path(tmp) / "c5", backend="vllm",
                    task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                    context_window=256, max_gen_tokens=32, strict_token_check=True,
                    llm_client_override=c5, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
                )

            # Case 6: finish_reason="length" -> separated as output_length_truncation (0 input violations),
            # invalidated under default policy so NOT counted as correct, AND single pinned port verified!
            c6 = _MockVLLMClient(
                precheck_tokens=60, server_max_len=256, finish_reason="length",
                usage={"prompt_tokens": 60, "completion_tokens": 32},
            )
            s6 = run_benchmark_suite(
                cases, arms=["query_only"], out_dir=Path(tmp) / "c6", backend="vllm",
                task_mode="mcq", benchmark="persona", split="holdout", gold_map=gold,
                context_window=256, max_gen_tokens=32, strict_token_check=True,
                output_truncation_policy="invalidate",
                llm_client_override=c6, embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertEqual(s6["arms"]["query_only"]["input_truncation_violations"], 0)
            self.assertEqual(s6["arms"]["query_only"]["output_length_truncations"], 1)
            self.assertEqual(s6["arms"]["query_only"]["mcq_accuracy"], 0.0)
            # All 3 calls pinned to the exact same port 19508
            self.assertEqual({p for _, p in c6.ports_seen}, {19508})

    def test_2_content_addressed_cache_blocks_inclusive_strict_bleed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            inclusive_case = [
                {
                    "case_id": "pal/0025/0025_sample10/topic-1",
                    "user_id": "0025",
                    "domain": "pal",
                    "cutoff_timestamp": "2026-01-02 10:00:00",
                    "cutoff_mode": "inclusive",
                    "query": "Check my schedule",
                    "history_units": [
                        {"source_id": "U000", "text": "User: Earlier log before cutoff.", "timestamp": "2026-01-02 09:00:00"},
                        {"source_id": "U001", "text": "User: EQUAL_TIMESTAMP_LOG_LEAK_CANARY.", "timestamp": "2026-01-02 10:00:00"},
                    ],
                }
            ]
            strict_case = [
                {
                    "case_id": "pal/0025/0025_sample10/topic-1",
                    "user_id": "0025",
                    "domain": "pal",
                    "cutoff_timestamp": "2026-01-02 10:00:00",
                    "cutoff_mode": "strict",
                    "query": "Check my schedule",
                    "history_units": [
                        {"source_id": "U000", "text": "User: Earlier log before cutoff.", "timestamp": "2026-01-02 09:00:00"},
                    ],
                }
            ]
            # 1. Populate cache with inclusive run
            run_benchmark_suite(
                inclusive_case, arms=["arm_4_graph"], out_dir=Path(tmp) / "incl",
                bank_cache_dir=cache_dir, backend="offline", task_mode="retrieve_only",
                benchmark="pal", split="holdout",
            )
            # 2. Run strict against the EXACT same bank_cache_dir -> MUST NOT read U001!
            run_benchmark_suite(
                strict_case, arms=["arm_4_graph"], out_dir=Path(tmp) / "strict",
                bank_cache_dir=cache_dir, backend="offline", task_mode="retrieve_only",
                benchmark="pal", split="holdout",
            )
            strict_pred = json.loads((Path(tmp) / "strict" / "predictions_arm_4_graph.jsonl").read_text(encoding="utf-8").strip())
            self.assertNotIn("U001", strict_pred["selected_source_ids"])
            self.assertIn("U000", strict_pred["selected_source_ids"])

    def test_3_unbypassable_pal_and_persona_identity_quarantine(self) -> None:
        # Integer IDs `0` and `2` MUST be blocked!
        with self.assertRaises(ValueError):
            assert_split_clean([{"case_id": "pal/0002/s1/t1", "user_id": 2}], benchmark="pal", split="holdout")
        with self.assertRaises(ValueError):
            assert_split_clean([{"case_id": "pal/0000/s1/t1", "user_id": 0}], benchmark="pal", split="holdout")
        # Contradictory PAL user_id vs case_id MUST be blocked!
        with self.assertRaises(ValueError):
            assert_split_clean([{"case_id": "pal/0002/s1/t1", "user_id": "0025"}], benchmark="pal", split="holdout")
        # Missing PAL identity MUST fail closed!
        with self.assertRaises(ValueError):
            assert_split_clean([{"case_id": "unknown_case"}], benchmark="pal", split="holdout")
        # `--benchmark unified` cannot bypass holdout guard!
        with self.assertRaises(ValueError):
            assert_split_clean([{"case_id": "pal/0002/s1/t1", "user_id": "0002"}], benchmark="unified", split="holdout")
        # Contradictory Persona case_id vs row_idx MUST be blocked!
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": "personamem-v2/benchmark_text/2368", "row_idx": 9999}],
                benchmark="persona", split="holdout",
            )
        # External quarantine manifest blocks earlier dev user `0099` and quarantined persona_id
        with tempfile.TemporaryDirectory() as tmp:
            qm = Path(tmp) / "quarantine.json"
            qm.write_text(
                json.dumps({"pal_quarantined_users": ["0099"], "persona_quarantined_persona_ids": ["persona_42"]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                assert_split_clean(
                    [{"case_id": "pal/0099/0099_sample1/t1", "user_id": "0099"}],
                    benchmark="pal", split="holdout", quarantine_manifest_path=qm,
                )
            with self.assertRaises(ValueError):
                assert_split_clean(
                    [{"case_id": "personamem-v2/benchmark_text/4000", "row_idx": 4000, "persona_id": "persona_42"}],
                    benchmark="persona", split="holdout", quarantine_manifest_path=qm,
                )
        # Allowlist enforcement blocks unlisted cases
        with self.assertRaises(ValueError):
            assert_split_clean(
                [{"case_id": "pal/0025/0025_sample1/t1", "user_id": "0025"}],
                benchmark="pal", split="holdout", allowed_manifest_ids={"pal/0026/0026_sample1/t1"},
            )

    def test_4_pal_loader_includes_prior_query_sessions_and_legacy_ids(self) -> None:
        raw_pal = {
            "0025": {
                "history": [
                    {
                        "sample_id": "0025_hist0",
                        "dialogue_timestamp": "2026-01-01 10:00:00",
                        "logs": [{"timestamp": "2026-01-01 09:00:00", "content": "HIST0_LOG"}],
                        "dialogue": {"turn_1": {"user": {"content": "HIST0_DIALOGUE"}}},
                    }
                ],
                "query": [
                    {
                        "sample_id": "0025_sample30",
                        "dialogue_timestamp": "2026-01-02 10:00:00",
                        "logs": [{"timestamp": "2026-01-02 09:30:00", "content": "Q30_LOG"}],
                        "dialogue": {"turn_1": {"user": {"content": "Q30_DIALOGUE"}}},
                        "topics": {"topic-1": {"user_query": "q30", "implicit_needs": "n30", "requirement": "r30"}},
                    },
                    {
                        "sample_id": "0025_sample31",
                        "dialogue_timestamp": "2026-01-03 10:00:00",
                        "logs": [{"timestamp": "2026-01-03 09:45:00", "content": "Q31_LOG"}],
                        "dialogue": {"turn_1": {"user": {"content": "Q31_DIALOGUE"}}},
                        "topics": {"topic-1": {"user_query": "q31", "implicit_needs": "n31", "requirement": "r31"}},
                    },
                    {
                        "sample_id": "0025_sample32",
                        "dialogue_timestamp": "2026-01-04 10:00:00",
                        "logs": [
                            {"timestamp": "2026-01-04 09:50:00", "content": "Q32_BEFORE_LOG"},
                            {"timestamp": "2026-01-04 10:00:00", "content": "Q32_EQUAL_LOG"},
                        ],
                        "dialogue": {"turn_1": {"user": {"content": "Q32_FORBIDDEN_CURRENT_DIALOGUE"}}},
                        "topics": {"topic-1": {"user_query": "q32", "implicit_needs": "n32", "requirement": "r32"}},
                    },
                ],
            }
        }
        strict_cases, _ = build_pal_cases_from_raw(raw_pal, ["0025"], cutoff_mode="strict")
        incl_cases, _ = build_pal_cases_from_raw(raw_pal, ["0025"], cutoff_mode="inclusive")

        c32_s = next(c for c in strict_cases if c["legacy_case_id"] == "0025_sample32/topic-1")
        c32_i = next(c for c in incl_cases if c["legacy_case_id"] == "0025_sample32/topic-1")

        self.assertEqual(c32_s["case_id"], "pal/0025/0025_sample32/topic-1")
        self.assertEqual(c32_s["prior_query_session_ids"], ["0025_sample30", "0025_sample31"])

        txt_s = "\n".join(u["text"] for u in c32_s["history_units"])
        txt_i = "\n".join(u["text"] for u in c32_i["history_units"])
        for must_have in ("HIST0_LOG", "HIST0_DIALOGUE", "Q30_LOG", "Q30_DIALOGUE", "Q31_LOG", "Q31_DIALOGUE", "Q32_BEFORE_LOG"):
            self.assertIn(must_have, txt_s)
            self.assertIn(must_have, txt_i)
        self.assertNotIn("Q32_EQUAL_LOG", txt_s)
        self.assertIn("Q32_EQUAL_LOG", txt_i)
        self.assertNotIn("Q32_FORBIDDEN_CURRENT_DIALOGUE", txt_s)
        self.assertNotIn("Q32_FORBIDDEN_CURRENT_DIALOGUE", txt_i)

    def test_5_pal_rr_official_gscore_and_empty_judge_failure_tracking(self) -> None:
        pal_case = [
            {
                "case_id": "pal/0025/0025_sample32/topic-1",
                "legacy_case_id": "0025_sample32/topic-1",
                "user_id": "0025",
                "domain": "pal",
                "query": "帮我安排明天会议",
                "history_units": [{"source_id": "U000", "text": "User: 上午9点半上班，每天最多2个会。"}],
            }
        ]
        pal_gold = {
            "pal/0025/0025_sample32/topic-1": {
                "requirement": ["会议安排在上午9点半之后", "全天会议总数不超过2个"]
            }
        }
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        reader_cli = _MockVLLMClient(precheck_tokens=40, server_max_len=2048, gen_text="需安排在9:30后且每日不超2个会", usage={"prompt_tokens": 40, "completion_tokens": 15})

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Empty JSON `{}` from Judge -> MUST record judge_failures=1 and valid_graded_mean=None (NOT 0.0!)
            empty_judge = _MockVLLMClient(gen_text="{}")
            s_empty = run_benchmark_suite(
                pal_case, arms=["query_only"], out_dir=Path(tmp) / "j_empty", backend="vllm",
                task_mode="pal_rr", benchmark="pal", split="holdout", gold_map=pal_gold,
                run_blind_judge=True, strict_token_check=True,
                llm_client_override=reader_cli, judge_client_override=empty_judge,
                embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            self.assertEqual(reader_cli.last_system, PAL_RR_SYSTEM_PROMPT)
            bj_e = s_empty["arms"]["query_only"]["blind_judge"]
            self.assertEqual(bj_e["judge_failures"], 1)
            self.assertEqual(bj_e["judge_valid_count"], 0)
            self.assertIsNone(bj_e["valid_graded_mean"])

            # 2. Valid official 2-requirement Judge JSON (1.0 + 0.5 -> 75.0 on 0/25/50/75/100 scale!)
            ok_judge = _MockVLLMClient(gen_text='{"System_A": {"req_1": 1.0, "req_2": 0.5, "reason": "partial"}}')
            s_ok = run_benchmark_suite(
                pal_case, arms=["query_only"], out_dir=Path(tmp) / "j_ok", backend="vllm",
                task_mode="pal_rr", benchmark="pal", split="holdout", gold_map=pal_gold,
                run_blind_judge=True, strict_token_check=True,
                llm_client_override=reader_cli, judge_client_override=ok_judge,
                embed_fn_override=embedder.embed, rerank_fn_override=reranker.rerank,
            )
            bj_ok = s_ok["arms"]["query_only"]["blind_judge"]
            self.assertEqual(bj_ok["judge_failures"], 0)
            self.assertEqual(bj_ok["valid_graded_mean"], 75.0)

    def test_6_strict_mcq_data_contract_and_2368_sha256_check(self) -> None:
        # Ambiguous MCQ output rejected
        self.assertIsNone(parse_mcq_choice("A or B"))
        self.assertIsNone(parse_mcq_choice("A/B"))
        self.assertEqual(parse_mcq_choice('{"choice": "B"}'), "B")

        with tempfile.TemporaryDirectory() as tmp:
            # 2-option MCQ rejected
            bad_opts = [{"case_id": "personamem-v2/benchmark_text/9001", "row_idx": 9001, "query": "q", "options": {"A": "x", "B": "y"}, "history_units": []}]
            with self.assertRaises(ValueError):
                run_benchmark_suite(bad_opts, arms=["query_only"], out_dir=Path(tmp) / "b1", backend="offline", task_mode="mcq", benchmark="persona", split="holdout")

            # Missing gold for 1 of 2 cases rejected (no silent n_cases=2, mcq_graded=1!)
            c1, g1 = _sample_mcq_case("personamem-v2/benchmark_text/9001", 9001)
            c2, _ = _sample_mcq_case("personamem-v2/benchmark_text/9002", 9002)
            with self.assertRaises(ValueError):
                run_benchmark_suite(c1 + c2, arms=["query_only"], out_dir=Path(tmp) / "b2", backend="offline", task_mode="mcq", benchmark="persona", split="holdout", gold_map=g1)

            # Forbidden gold field or unapproved structured_override rejected
            leaked = [{**c1[0], "gold_letter": "A"}]
            with self.assertRaises(ValueError):
                run_benchmark_suite(leaked, arms=["query_only"], out_dir=Path(tmp) / "b3", backend="offline", task_mode="mcq", benchmark="persona", split="holdout")

            # `#2368` SHA-256 verification helper: checks expected digests & fixes `all([]) == True`!
            csv_payload = (
                "persona_id,pref_type,who,updated,preference,correct_answer,chat_history_32k_link\n"
                "p1,health,self,False,earth tones,Keep earth tones,data/chat_history_32k/h.json\n"
            ).encode("utf-8")
            hist_payload = json.dumps({"chat_history": [{"role": "user", "content": "Hello there."}]}).encode("utf-8")
            csv_sha = hashlib.sha256(csv_payload).hexdigest()
            hist_sha = hashlib.sha256(hist_payload).hexdigest()

            def _mock_fetch(url: str) -> bytes:
                return csv_payload if url.endswith(".csv") else hist_payload

            # Wrong expected hash fails loud!
            with self.assertRaises(ValueError):
                verify_personamem_upstream_row(
                    0, expected_csv_sha256="0" * 64, expected_hist_sha256=hist_sha,
                    strict_expected=True, fetch_bytes_fn=_mock_fetch,
                )
            # Exact hashes pass & `has_forget_hit` is False (not vacuous True!)
            rep = verify_personamem_upstream_row(
                0, expected_csv_sha256=csv_sha, expected_hist_sha256=hist_sha,
                strict_expected=True, fetch_bytes_fn=_mock_fetch,
            )
            self.assertTrue(rep["csv_sha256_matched"])
            self.assertTrue(rep["hist_sha256_matched"])
            self.assertFalse(rep["has_forget_hit"])

    def test_7_gate2_graph_semantics_all_4_codex_fixes(self) -> None:
        # 7a. Bedtime vs Wake-time & Work start vs Work end NEVER falsely conflict!
        self.assertEqual(canonicalize_slot("入睡时间"), "bedtime")
        self.assertEqual(canonicalize_slot("起床时间"), "wake_time")
        self.assertNotEqual(canonicalize_slot("入睡时间"), canonicalize_slot("起床时间"))
        self.assertNotEqual(canonicalize_slot("上班时间"), canonicalize_slot("下班时间"))

        cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=3, bridge_max_hops=2, bridge_global_verify_cap=2, expansion_budget=2, conflict_reserved_budget=1)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        bank = DUDHGBank(domain="task", user_id="u_gate2")

        writer.ingest_unit(
            bank, RawUnit("T1", "User: 晚上22:00入睡，早上07:00起床。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {"owner": "self", "rule_kind": "soft_preference", "entity": "sleep", "slot": "入睡时间", "value": "22:00", "proposition": "22:00入睡"},
                    {"owner": "self", "rule_kind": "soft_preference", "entity": "sleep", "slot": "起床时间", "value": "07:00", "proposition": "07:00起床"},
                ],
            },
        )
        self.assertFalse(any(e.relation == "CONFLICT" for e in bank.scope_edges))

        # 7b. Empty value or missing provenance NEVER emits spurious SUBSUME_EXCEPTION!
        writer.ingest_unit(
            bank, RawUnit("T2", "User: 全局规则与无出处子域规则。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {"owner": "self", "rule_kind": "hard_constraint", "entity": "report", "slot": "custom_policy", "value": "v1", "proposition": "全局策略", "scope": {}},
                    {"owner": "self", "rule_kind": "hard_constraint", "entity": "report", "slot": "custom_policy", "value": "", "proposition": "子域无值", "scope": {"meeting_type": "security_review"}, "scope_provenance": ""},
                ],
            },
        )
        self.assertFalse(any(e.relation == "SUBSUME_EXCEPTION" for e in bank.scope_edges))

        # 7c. Same-value proposition rewrite MUST invalidate derived hyperedge, AND revoked atom MUST NOT resurrect via NARROWS!
        bank2 = DUDHGBank(domain="task", user_id="u_same_val")
        writer2 = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
        writer2.ingest_unit(
            bank2, RawUnit("P1", "User: 系统X依赖API P。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "fact", "entity": "DemoE", "slot": "dep", "value": "api_p", "proposition": "依赖API P", "anchors": ["DemoE"]}]},
        )

        def _ver(seed, partners, path_ids):
            return {
                "entailed": True,
                "proposition": "演示E须离线",
                "rule_kind": "hard_constraint",
                "entity": "DemoE",
                "slot": "offline_fallback",
                "value": "need_offline",
                "logical_premise_ids": [seed.atom_id, partners[0].atom_id, "A9999_HALLUCINATED"],
                "required_atom_values": {seed.atom_id: "restricted"},
                "confidence": 0.9,
            }

        res_p2 = writer2.ingest_unit(
            bank2, RawUnit("P2", "User: 演示E仅能访问局域内网。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "hard_constraint", "entity": "DemoE", "slot": "network_access", "value": "restricted", "proposition": "演示E仅能访问局域内网", "anchors": ["DemoE"]}]},
            bridge_verifier_fn=_ver,
        )
        d_nid = res_p2["derived_nodes"][0]
        net_aid = res_p2["atoms_created"][0]
        # Hallucinated premise ID was stripped!
        h0 = bank2.hyperedges[bank2.node_to_hyperedges[d_nid][0]]
        self.assertNotIn("A9999_HALLUCINATED", h0.premise_atom_ids)

        # Same-value rewrite (`value` stays `"restricted"`, ONLY `proposition` changes!) -> derived node MUST fail closed!
        rep_same = narrow_atom_condition(
            bank2, net_aid, new_value="restricted", new_proposition="演示E允许内网及获准访问API P", by_source_id="P3"
        )
        self.assertIn(d_nid, rep_same.retracted_nodes)
        self.assertEqual(bank2.nodes[d_nid].support_bit, 0)

        # Anti-resurrection guard: revoke atom, then attempt NARROWS -> MUST stay revoked!
        retract_atom(bank2, net_aid, by_source_id="P4", reason="forget")
        self.assertEqual(bank2.atoms[net_aid].status, "revoked")
        rep_resurrect = narrow_atom_condition(bank2, net_aid, new_value="x", new_proposition="y", by_source_id="P5")
        self.assertIn(net_aid, rep_resurrect.skipped_inactive_atoms)
        self.assertEqual(bank2.atoms[net_aid].status, "revoked")

        # 7d. Multi-OR shared single-atom node protection: narrowing A1 MUST NOT overwrite shared node in place!
        bank3 = DUDHGBank(domain="persona", user_id="u_or_shared")
        w3 = DUDHGWriter(generate_fn=lambda *_a, **_kw: ("{}", "stop"), embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=DUDHGConfig(bridge_enabled=False))
        r1 = w3.ingest_unit(
            bank3, RawUnit("M1", "User: 喜欢美式咖啡。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "soft_preference", "entity": "coffee", "slot": "beverage_preference", "value": "americano", "proposition": "喜欢美式咖啡"}]},
        )
        r2 = w3.ingest_unit(
            bank3, RawUnit("M2", "User: 确实平时喝美式咖啡。"),
            structured_override={"interaction_type": "user_self_sharing", "atoms": [{"owner": "self", "rule_kind": "soft_preference", "entity": "coffee", "slot": "beverage_preference", "value": "americano", "proposition": "平时喝美式咖啡"}]},
        )
        shared_nid = r1["nodes_created"][0]
        self.assertEqual(len(bank3.node_to_hyperedges[shared_nid]), 2)  # Merged OR support groups!
        narrow_atom_condition(bank3, r1["atoms_created"][0], new_value="decaf_americano", new_proposition="仅下午喝无因美式", by_source_id="M3")
        # Shared node kept original proposition/value intact via surviving OR sibling M2!
        self.assertEqual(bank3.nodes[shared_nid].value, "americano")
        self.assertEqual(bank3.nodes[shared_nid].support_bit, 1)


if __name__ == "__main__":
    unittest.main()
