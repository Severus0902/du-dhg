"""Unit tests for 5-Way Scope Algebra, Subsume Exception Inheritance, Anti-Spurious Split,
Conflict-First Precedence, and JSON Bank Round-Trip Serialization."""
from __future__ import annotations

import unittest

from du_dhg import (
    DUDHGWriter,
    DUDHGBank,
    DUDHGConfig,
    LocalBM25Reranker,
    LocalHashEmbedder,
    RawUnit,
    ScopeAdjudicator,
    classify_scope_relation,
)


class TestScopeAlgebra(unittest.TestCase):
    def test_five_scope_relations_and_anti_spurious_split(self) -> None:
        self.assertEqual(classify_scope_relation({"trip_type": "business"}, {"trip_type": "business"})[0], "EQUAL")
        self.assertEqual(classify_scope_relation({"trip_type": "business"}, {"trip_type": "family"})[0], "DISJOINT")
        # Anti-spurious-differentiation guard: without provenance, do NOT fabricate DISJOINT
        self.assertEqual(
            classify_scope_relation({"trip_type": "business"}, {"trip_type": "family"}, has_provenance_b=False)[0],
            "UNKNOWN",
        )
        rel, direction = classify_scope_relation({}, {"meeting_type": "security_review"})
        self.assertEqual((rel, direction), ("SUBSUME", "a_subsumes_b"))
        self.assertEqual(
            classify_scope_relation({"region": "overseas"}, {"service": "payment"})[0],
            "OVERLAP",
        )

    def test_subsume_exception_overrides_only_conflicting_slot_and_inherits_others(self) -> None:
        cfg = DUDHGConfig(bridge_enabled=False)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="task", user_id="u_review")

        # S2: Global project report rules (two independent slots: summary_format & code_policy)
        writer.ingest_unit(
            bank,
            RawUnit("S2", "User: 全体项目汇报统一用三点式极简摘要，且不要贴代码。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "project_report",
                        "slot": "summary_format",
                        "value": "three_bullet_brief",
                        "proposition": "全体项目汇报采用三点式极简摘要",
                        "scope": {},
                        "confidence": 0.90,
                    },
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "project_report",
                        "slot": "code_policy",
                        "value": "no_code",
                        "proposition": "全体项目汇报不贴代码",
                        "scope": {},
                        "confidence": 0.90,
                    },
                ],
            },
        )
        # S9: Specific exception for security review (overrides code_policy + adds log attachment slot)
        writer.ingest_unit(
            bank,
            RawUnit("S9", "User: 安全合规专项评审例外：必须逐行附核心鉴权代码和异常日志。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "project_report",
                        "slot": "code_policy",
                        "value": "include_auth_code",
                        "proposition": "安全合规专项评审须逐行附核心鉴权代码",
                        "scope": {"meeting_type": "security_review"},
                        "scope_provenance": "安全合规专项评审例外",
                        "confidence": 0.95,
                    },
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "project_report",
                        "slot": "log_attachment",
                        "value": "attach_error_logs",
                        "proposition": "安全合规专项评审须附异常日志",
                        "scope": {"meeting_type": "security_review"},
                        "scope_provenance": "安全合规专项评审",
                        "confidence": 0.95,
                    },
                ],
            },
        )

        self.assertTrue(any(e.relation == "SUBSUME_EXCEPTION" for e in bank.scope_edges))

        adj = ScopeAdjudicator().adjudicate(
            list(bank.nodes.values()),
            query_scope={"meeting_type": "security_review"},
            scope_edges=bank.scope_edges,
        )
        active_vals = {n.slot: n.value for n in adj.active_hard}
        # Code policy overridden to child exception, summary_format inherited from parent, log_attachment added!
        self.assertEqual(active_vals["code_policy"], "include_auth_code")
        self.assertEqual(active_vals["summary_format"], "three_bullet_brief")
        self.assertEqual(active_vals["log_attachment"], "attach_error_logs")
        self.assertEqual(len(adj.suppressed_by_exception), 1)

    def test_equal_scope_different_value_without_override_becomes_conflict_and_roundtrips(self) -> None:
        cfg = DUDHGConfig(bridge_enabled=False)
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        writer = DUDHGWriter(
            generate_fn=lambda *_a, **_kw: ("{}", "stop"),
            embed_fn=embedder.embed,
            rerank_fn=reranker.rerank,
            cfg=cfg,
        )
        bank = DUDHGBank(domain="persona", user_id="u_conf")

        writer.ingest_unit(
            bank,
            RawUnit("U1", "User: 周会报告请用英文写。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "weekly_report",
                        "slot": "language",
                        "value": "english",
                        "proposition": "周会报告用英文写",
                        "scope": {"meeting_type": "weekly"},
                        "scope_provenance": "周会报告",
                    }
                ],
            },
        )
        # Second conflicting claim on same scope WITHOUT explicit SUPERSEDES override -> CONFLICT!
        writer.ingest_unit(
            bank,
            RawUnit("U2", "User: 周会报告写中文吧。"),
            structured_override={
                "interaction_type": "user_self_sharing",
                "atoms": [
                    {
                        "owner": "self",
                        "rule_kind": "hard_constraint",
                        "entity": "weekly_report",
                        "slot": "language",
                        "value": "chinese",
                        "proposition": "周会报告用中文写",
                        "scope": {"meeting_type": "weekly"},
                        "scope_provenance": "周会报告",
                    }
                ],
            },
        )
        self.assertTrue(any(e.relation == "CONFLICT" for e in bank.scope_edges))

        # JSON persistence round-trip preserves nodes, hyperedges, scope edges, and conflict flags
        reloaded = DUDHGBank.from_dict(bank.to_dict())
        adj = ScopeAdjudicator().adjudicate(
            list(reloaded.nodes.values()),
            query_scope={"meeting_type": "weekly"},
            scope_edges=reloaded.scope_edges,
        )
        self.assertTrue(adj.needs_clarification)
        self.assertEqual(len(adj.clarify_conflicts), 1)
        self.assertEqual(len(adj.active_hard), 0)


if __name__ == "__main__":
    unittest.main()
