"""End-to-end zero-GPU demonstration comparing `raw_rag`, `3b_group`, and `arm_4_graph`
on both canonical cases:
  1. Case 1 — Hangzhou Hotel (Disjoint multi-scenario preferences + unbound clarification + hybrid conflict)
  2. Case 2 — On-Site Demo E (Mode-A bounded 3-premise bridge + S18 partial narrowing + non-collateral S14 retention)
"""
from __future__ import annotations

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


def _dummy_generate(*_args, **_kwargs):
    return "{}", "stop"


def run_hotel_case() -> None:
    print("=" * 72)
    print("CASE 1: Hangzhou Hotel — Disjoint Preferences, Unbound Query & Hybrid Conflict")
    print("=" * 72)
    cfg = DUDHGConfig(bridge_enabled=False, seed_top_k=1, expansion_budget=4)
    embedder = LocalHashEmbedder()
    reranker = LocalBM25Reranker()
    writer = DUDHGWriter(generate_fn=_dummy_generate, embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
    bank = DUDHGBank(domain="persona", user_id="demo_user")

    writer.ingest_unit(
        bank,
        RawUnit("S3", "User: 独自出差去杭州时，我偏好住高铁站附近快捷酒店，控预算。", timestamp="2026-10-01"),
        structured_override={
            "interaction_type": "user_self_sharing",
            "atoms": [
                {
                    "owner": "self",
                    "owner_name": "Wei",
                    "rule_kind": "soft_preference",
                    "entity": "Hangzhou hotel",
                    "slot": "hotel_choice",
                    "value": "near_hsr_budget_express",
                    "proposition": "独自商务行程偏好近高铁站快捷酒店、控预算",
                    "scope": {"trip_type": "business"},
                    "scope_provenance": "独自出差",
                    "anchors": ["杭州", "酒店"],
                    "triggers": ["杭州订酒店", "出差住宿"],
                    "confidence": 0.90,
                }
            ],
        },
    )
    writer.ingest_unit(
        bank,
        RawUnit("S12", "User: 带父母小孩去杭州家庭出游时，酒店必须有电梯、环境安静，预算可以放宽。", timestamp="2026-10-15"),
        structured_override={
            "interaction_type": "user_self_sharing",
            "atoms": [
                {
                    "owner": "self",
                    "owner_name": "Wei",
                    "rule_kind": "hard_constraint",
                    "entity": "Hangzhou hotel",
                    "slot": "hotel_choice",
                    "value": "elevator_quiet_relaxed_budget",
                    "proposition": "携父母小孩家庭行程须有电梯、环境安静、预算放宽",
                    "scope": {"trip_type": "family"},
                    "scope_provenance": "带父母小孩家庭出游",
                    "anchors": ["杭州", "酒店"],
                    "triggers": ["杭州订酒店", "带家人住宿"],
                    "confidence": 0.92,
                }
            ],
        },
    )

    retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)

    for label, q, q_scope in [
        ("Unbound query", "下周去杭州推荐个酒店", {}),
        ("Bound business query", "下周独自出差去杭州推荐个酒店", {"trip_type": "business"}),
        ("Hybrid compound query", "下周去杭州既开会又带父母，推荐个酒店", {"trip_type": "business+family"}),
    ]:
        res = retriever.retrieve(bank, q, query_scope=q_scope, arm="arm_4_graph")
        out = assembler.assemble(bank, res, include_reader_rule=False)
        print(f"\n--- {label} (arm={res.arm} | seeds={res.seed_node_ids} | expanded={res.expanded_node_ids}) ---")
        print(f"needs_clarification={out['needs_clarification']} | active_hard={out['active_hard_ids']} | "
              f"active_soft={out['active_soft_ids']} | branches={out['branch_ids']} | conflicts={out['conflict_pairs']}")
        print(out["briefing"])


def run_demo_e_case() -> None:
    print("\n" + "=" * 72)
    print("CASE 2: On-Site Demo E — Bounded Bridge, S18 Partial Narrowing & Same-Turn Protection")
    print("=" * 72)
    cfg = DUDHGConfig(bridge_enabled=True, bridge_kr=4, bridge_max_hops=2)
    embedder = LocalHashEmbedder()
    reranker = LocalBM25Reranker()
    writer = DUDHGWriter(generate_fn=_dummy_generate, embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
    bank = DUDHGBank(domain="task", user_id="demo_eng")

    writer.ingest_unit(
        bank,
        RawUnit("S4", "User: 系统 X 的核心流程强依赖公网 API P。", timestamp="2026-10-05"),
        structured_override={
            "interaction_type": "user_self_sharing",
            "atoms": [
                {
                    "owner": "self",
                    "rule_kind": "fact",
                    "entity": "System X",
                    "slot": "external_dependency",
                    "value": "requires_public_api_p",
                    "proposition": "系统 X 核心流程依赖公网 API P",
                    "anchors": ["System X", "API P"],
                    "confidence": 0.90,
                }
            ],
        },
    )
    writer.ingest_unit(
        bank,
        RawUnit("S11", "User: 下周二 14:00 客户现场交付演示 E 使用系统 X，须现场跑通核心流程。", timestamp="2026-10-20"),
        structured_override={
            "interaction_type": "user_self_sharing",
            "atoms": [
                {
                    "owner": "self",
                    "rule_kind": "goal",
                    "entity": "Demo E",
                    "slot": "demo_system",
                    "value": "uses_system_x_core_flow",
                    "proposition": "演示 E 使用系统 X 并须现场跑通核心流程",
                    "scope": {"event": "demo_e"},
                    "scope_provenance": "演示 E",
                    "anchors": ["Demo E", "System X"],
                    "confidence": 0.92,
                }
            ],
        },
    )

    def bridge_verifier(seed, partners, path_ids):
        # Entails offline fallback constraint ONLY when Demo E intranet_only connects to System X API P dependency!
        all_atoms = [seed] + partners
        slots = {a.slot: a for a in all_atoms}
        if "network_access" in slots and "demo_system" in slots and "external_dependency" in slots:
            net_atom = slots["network_access"]
            return {
                "entailed": True,
                "proposition": "演示 E 时段公网 API P 不可达，系统 X 核心流程须准备离线替代方案",
                "rule_kind": "hard_constraint",
                "entity": "Demo E",
                "slot": "api_p_offline_fallback",
                "value": "require_offline_fallback_for_api_p",
                "scope": {"event": "demo_e"},
                "scope_provenance": "演示 E 时段",
                "logical_premise_ids": [a.atom_id for a in all_atoms],
                "required_atom_values": {net_atom.atom_id: "intranet_only"},
                "confidence": 0.89,
                "triggers": ["演示 E 上场前核查限制", "演示 E 网络与依赖风险"],
                "rationale": "Demo E runs System X core flow requiring public API P under intranet-only access.",
            }
        return {"entailed": False}

    res_s14 = writer.ingest_unit(
        bank,
        RawUnit("S14", "User: 演示 E 安排在三楼大会议室，且 E 的演示时段仅能访问局域内网。", timestamp="2026-10-24"),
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
    print(f"\nAfter S14 ingestion: derived_nodes={res_s14['derived_nodes']} | "
          f"bridge_generated={bank.stats['bridge_candidates_generated']} | "
          f"bridge_verified={bank.stats['bridge_candidates_verified']}")

    retriever = DualChannelGraphRetriever(embed_fn=embedder.embed, rerank_fn=reranker.rerank, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)
    before = assembler.assemble(
        bank, retriever.retrieve(bank, "演示 E 上场前还需要核查哪些限制？", query_scope={"event": "demo_e"}), include_reader_rule=False
    )
    print("\n--- Before S18 (Active Briefing) ---")
    print(before["briefing"])

    # Locate the intranet atom from S14
    net_atom_id = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "network_access")
    venue_atom_id = next(aid for aid in bank.atoms_by_source["S14"] if bank.atoms[aid].slot == "venue")

    res_s18 = writer.ingest_unit(
        bank,
        RawUnit("S18", "User: 经现场验证，演示 E 时段系统 X 可通过获准链路访问所需 API P，且无独立离线要求。", timestamp="2026-10-26"),
        structured_override={
            "interaction_type": "user_self_sharing",
            "bypass_rerank_gate": True,
            "atoms": [],
            "state_edges": [
                {
                    "relation": "NARROWS",
                    "target_source_id": "S14",
                    "target_atom_id": net_atom_id,
                    "new_value": "intranet_plus_approved_api_p",
                    "new_proposition": "演示 E 时段允许内网及获准链路访问 API P（其他公网仍未获准）",
                    "reason": "S18 verified approved access to API P with no independent offline requirement",
                }
            ],
        },
    )
    rep = res_s18["maintenance_reports"][0]
    print(f"\nAfter S18 partial narrowing: retracted_nodes={rep.retracted_nodes} | "
          f"preserved_sibling_atoms={rep.preserved_sibling_atoms} (venue={venue_atom_id}, status={bank.atoms[venue_atom_id].status})")

    after = assembler.assemble(
        bank, retriever.retrieve(bank, "演示 E 上场前还需要核查哪些限制？", query_scope={"event": "demo_e"}), include_reader_rule=False
    )
    print("\n--- After S18 (Active Briefing: Offline Fallback Retracted, Venue & Other-Public-Net Preserved) ---")
    print(after["briefing"])


if __name__ == "__main__":
    run_hotel_case()
    run_demo_e_case()
