"""Dual-Channel Max-Fusion Retriever & Controlled Read-Time Comparison (`3b-group` vs `Arm 4 Graph`).

Strictly decouples graph topology value from generic indexing/maintenance value:
  - Both `3b_group` and `arm_4_graph` operate over the EXACT SAME `DUDHGBank`,
    same active/conflicted candidate pool, same Dual-Channel Max-Fusion seeds, same
    online expansion budget (`cfg.expansion_budget`), same `ScopeAdjudicator`, and same
    SIM Briefing assembler.
  - `3b_group` (Strong Flat Control): expands seeds by pulling all peer nodes sharing
    multi-key flat group keys `("slot", ...)` / `("entity", ...)` from `bank.flat_groups`.
  - `arm_4_graph` (Typed 1-Hop Graph Expansion): expands seeds along directional typed
    `ScopeEdge`s (`SUBSUME_EXCEPTION` bidirectional parent/child, `COEXIST_DISJOINT` /
    `OVERLAP_COEXIST` / `CONFLICT` bidirectional branches & conflicts; `REVISE_SAME_SCOPE`
    kept for provenance only) with reserved budget protection for conflicts & unbound branches.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .bm25 import SimpleBM25
from .config import DUDHGConfig
from .llm_clients import dot_product
from .schema import DUDHGBank, ConditionalNode, is_comparison_slot, normalize_key
from .scope_algebra import AdjudicationResult, ScopeAdjudicator

EmbedFn = Callable[[list[str]], list[list[float]]]
RerankFn = Callable[[str, list[str], int], list[tuple[int, float]]]


@dataclass
class RetrievalResult:
    """Structured output of read-time seed recall, controlled expansion, and adjudication."""
    arm: str                                    # "raw_rag" | "3b_group" | "arm_4_graph"
    query: str
    query_scope: dict[str, str]
    ranked_raw_sids: list[str] = field(default_factory=list)
    raw_scores: dict[str, float] = field(default_factory=dict)
    seed_node_ids: list[str] = field(default_factory=list)
    expanded_node_ids: list[str] = field(default_factory=list)
    node_scores: dict[str, float] = field(default_factory=dict)
    candidate_nodes: list[ConditionalNode] = field(default_factory=list)
    adjudication: AdjudicationResult = field(default_factory=AdjudicationResult)
    expansion_ops: int = 0                      # exact workload telemetry for cost comparison
    budget_truncated_clarify: bool = False


class DualChannelGraphRetriever:
    """Dual-Channel Max-Fusion seed recall + controllable `raw_rag` / `3b_group` / `arm_4_graph` arms."""

    def __init__(
        self,
        *,
        embed_fn: EmbedFn,
        rerank_fn: RerankFn,
        adjudicator: ScopeAdjudicator | None = None,
        cfg: DUDHGConfig | None = None,
    ):
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self.adjudicator = adjudicator or ScopeAdjudicator()
        self.cfg = cfg or DUDHGConfig()

    def retrieve(
        self,
        bank: DUDHGBank,
        query: str,
        *,
        query_scope: dict[str, str] | None = None,
        arm: str = "arm_4_graph",
        explicit_temp_override_slots: set[str] | None = None,
        adjudicate_mode: str = "shared_pairwise",
    ) -> RetrievalResult:
        """Run end-to-end read-time retrieval & adjudication under the chosen arm.

        `adjudicate_mode`:
          - `"shared_pairwise"` (default): BOTH `3b_group` and `arm_4_graph` pass `scope_edges=None`
            to `ScopeAdjudicator` so BOTH arms run the exact identical adjudication code over their
            expanded candidate set—isolating pure graph expansion topology as the ONLY variable!
          - `"graph_edges"`: `arm_4_graph` uses pre-indexed `bank.scope_edges` while `3b_group`
            uses `scope_edges=None`.
        """
        if arm not in ("raw_rag", "3b_group", "arm_4_graph"):
            raise ValueError(f"Unsupported arm={arm!r}; expected 'raw_rag', '3b_group', or 'arm_4_graph'")
        q_scope = dict(query_scope or {})
        q_vec = self.embed_fn([query])[0]

        # Step 1: Channel 1 — L0 raw archive lexical+dense hybrid -> rerank
        raw_texts = [u.text for u in bank.raw_units]
        raw_bm25 = SimpleBM25(raw_texts).scores(query) if raw_texts else []
        n_raw = len(bank.raw_units)
        raw_pool_scores: dict[int, float] = {}
        for idx in range(n_raw):
            d_sc = dot_product(bank.raw_vecs[idx], q_vec) if idx < len(bank.raw_vecs) else 0.0
            raw_pool_scores[idx] = d_sc + 0.3 * (raw_bm25[idx] if idx < len(raw_bm25) else 0.0)

        top_raw_idx = sorted(range(n_raw), key=lambda i: -raw_pool_scores[i])[: min(self.cfg.dense_top_n, n_raw)]
        raw_docs = [bank.raw_units[i].text for i in top_raw_idx]
        raw_rr = self.rerank_fn(query, raw_docs, 1024) if raw_docs else []
        raw_score_by_sid: dict[str, float] = {
            bank.raw_units[top_raw_idx[pos]].source_id: sc for pos, sc in raw_rr
        }

        if arm == "raw_rag":
            ranked_sids = sorted(raw_score_by_sid, key=lambda s: -raw_score_by_sid[s])[: self.cfg.final_top_k]
            return RetrievalResult(
                arm=arm,
                query=query,
                query_scope=q_scope,
                ranked_raw_sids=ranked_sids,
                raw_scores=raw_score_by_sid,
            )

        # Step 2: Channel 2 — Dual-Channel Max-Fusion over live L2 ConditionalNodes (B_v == 1, INCLUDING CONFLICTED!)
        # Never pre-filter CONFLICTED nodes out of the seed pool!
        live_nodes = [n for n in bank.nodes.values() if n.support_bit == 1 and n.temporal_active]
        node_score_by_id: dict[str, float] = {}
        if live_nodes:
            node_docs = [n.search_text() for n in live_nodes]
            node_bm25 = SimpleBM25(node_docs).scores(query)
            pre_order = sorted(
                range(len(live_nodes)),
                key=lambda i: -(
                    (dot_product(bank.node_vecs[live_nodes[i].node_id], q_vec) if live_nodes[i].node_id in bank.node_vecs else 0.0)
                    + 0.35 * node_bm25[i]
                ),
            )[: min(self.cfg.dense_top_n, len(live_nodes))]
            rr_nodes = self.rerank_fn(query, [node_docs[i] for i in pre_order], 512)
            for pos, l2_sc in rr_nodes:
                node = live_nodes[pre_order[pos]]
                # Single-atom nodes benefit from Dual-Channel Max-Fusion with their L0 raw unit;
                # Multi-premise derived nodes MUST be scored by their own L2 proposition+triggers (`l2_sc`)
                # to prevent cross-topic score leakage from unrelated paragraphs inside multi-topic sessions!
                if node.derived:
                    node_score_by_id[node.node_id] = l2_sc
                else:
                    src_sids = bank.source_ids_for_node(node.node_id)
                    l0_best = max((raw_score_by_sid.get(s, -1e9) for s in src_sids), default=-1e9)
                    node_score_by_id[node.node_id] = max(l2_sc, l0_best)

        # Also boost L0 raw ranking with Dual-Channel Max-Fusion from L1 atoms (including withdrawals & 3rd-party)
        atom_list = [a for a in bank.atoms.values() if a.status == "active"]
        if atom_list:
            atom_docs = [a.search_text() for a in atom_list]
            rr_atoms = self.rerank_fn(query, atom_docs, 512)
            for pos, a_sc in rr_atoms:
                asid = atom_list[pos].source_id
                if a_sc > raw_score_by_sid.get(asid, -1e9):
                    raw_score_by_sid[asid] = a_sc

        seed_node_ids = sorted(node_score_by_id, key=lambda nid: -node_score_by_id[nid])[: self.cfg.seed_top_k]

        # Gate out low-relevance off-topic derived summaries so they cannot hijack the online briefing,
        # while keeping directly matched seeds and expanded conflict/branch peers.
        if node_score_by_id:
            max_rel = max(node_score_by_id.values())
            rel_floor = max(0.05, max_rel * 0.25)
            filtered_seeds = [
                nid for nid in seed_node_ids
                if (not bank.nodes[nid].derived) or (node_score_by_id.get(nid, 0.0) >= rel_floor)
            ]
            if filtered_seeds:
                seed_node_ids = filtered_seeds

        # Step 3: Controlled Same-Pool Expansion (`3b_group` vs `arm_4_graph`) under identical budget!
        if arm == "3b_group":
            expanded_ids, ops, truncated = self._expand_flat_3b_group(bank, seed_node_ids)
        else:
            expanded_ids, ops, truncated = self._expand_typed_graph_arm4(bank, seed_node_ids)

        pool_ids = list(dict.fromkeys(seed_node_ids + expanded_ids))
        candidate_nodes = [bank.nodes[nid] for nid in pool_ids if nid in bank.nodes]

        # Step 4: Shared 3-State ScopeMatch + Conflict-First Adjudication
        # Under default `adjudicate_mode="shared_pairwise"`, BOTH `3b_group` and `arm_4_graph`
        # run the exact same pairwise ScopeAdjudicator code over `candidate_nodes` so pure
        # read-time expansion topology is isolated without any adjudicator confound!
        use_preindexed = (arm == "arm_4_graph") and (adjudicate_mode == "graph_edges")
        adjudication = self.adjudicator.adjudicate(
            candidate_nodes,
            query_scope=q_scope,
            query_text=query,
            scope_edges=bank.scope_edges if use_preindexed else None,
            explicit_temp_override_slots=explicit_temp_override_slots,
        )
        # Re-rank adjudicated active lists by query relevance FIRST (tie-broken by support_score c(v)),
        # preventing high-confidence off-topic nodes from crowding out query-relevant evidence!
        def _rel_key(n: ConditionalNode) -> tuple[float, float, str]:
            return (-round(node_score_by_id.get(n.node_id, 0.0), 3), -n.support_score, n.node_id)

        adjudication.active_hard.sort(key=_rel_key)
        adjudication.active_soft.sort(key=_rel_key)
        adjudication.conditional_branches.sort(key=_rel_key)
        if truncated:
            adjudication.needs_clarification = True
            adjudication.clarification_reasons.append("Expansion budget reached before inspecting all conflict/branch peers")

        # Promote verbatim L0 source_ids of surviving active/conflict/branch nodes into raw ranking
        ranked_sids = sorted(raw_score_by_sid, key=lambda s: -raw_score_by_sid[s])
        for n in (
            adjudication.active_hard
            + adjudication.active_soft
            + adjudication.conditional_branches
            + [x for pair in adjudication.clarify_conflicts for x in (pair[0], pair[1])]
        ):
            for sid in bank.source_ids_for_node(n.node_id):
                if sid not in ranked_sids:
                    ranked_sids.append(sid)

        return RetrievalResult(
            arm=arm,
            query=query,
            query_scope=q_scope,
            ranked_raw_sids=ranked_sids[: self.cfg.final_top_k],
            raw_scores=raw_score_by_sid,
            seed_node_ids=seed_node_ids,
            expanded_node_ids=expanded_ids,
            node_scores=node_score_by_id,
            candidate_nodes=candidate_nodes,
            adjudication=adjudication,
            expansion_ops=ops,
            budget_truncated_clarify=truncated,
        )

    def _expand_flat_3b_group(self, bank: DUDHGBank, seed_ids: list[str]) -> tuple[list[str], int, bool]:
        """Strong non-graph baseline `3b-group`: union of multi-key flat groups up to identical budget."""
        budget = self.cfg.expansion_budget
        seen = set(seed_ids)
        expanded: list[str] = []
        ops = 0
        truncated = False

        for sid in seed_ids:
            node = bank.nodes.get(sid)
            if not node:
                continue
            keys: list[tuple[str, str]] = []
            if is_comparison_slot(node.slot):
                keys.append(("owner_slot", f"{node.owner}:{normalize_key(node.slot)}"))
            if node.entity:
                keys.append(("entity", normalize_key(node.entity)))
            for key in keys:
                members = bank.flat_groups.get(key, [])
                ops += len(members)
                for peer_id in members:
                    if peer_id in seen:
                        continue
                    peer = bank.nodes.get(peer_id)
                    if not peer or peer.support_bit != 1 or not peer.temporal_active:
                        continue
                    if len(expanded) >= budget:
                        truncated = True
                        break
                    seen.add(peer_id)
                    expanded.append(peer_id)
        return expanded, ops, truncated

    def _expand_typed_graph_arm4(self, bank: DUDHGBank, seed_ids: list[str]) -> tuple[list[str], int, bool]:
        """Arm 4 Typed 1-Hop Scope Expansion with Conflict & Unbound Branch Budget Protection.

        Directional rules:
          - `CONFLICT`, `COEXIST_DISJOINT`, `OVERLAP_COEXIST`: bidirectional 1-hop expansion.
          - `SUBSUME_EXCEPTION`: parent->child (check exceptions) & child->parent (check inheritance).
          - `REVISE_SAME_SCOPE`: provenance only (NEVER pull outdated superseded versions into output!).
        Priority queue reserves `cfg.conflict_reserved_budget` slots for CONFLICT / DISJOINT / SUBSUME peers.
        """
        budget = self.cfg.expansion_budget
        seen = set(seed_ids)
        priority_peers: list[str] = []   # CONFLICT / DISJOINT / SUBSUME
        normal_peers: list[str] = []     # OVERLAP_COEXIST
        ops = 0

        for sid in seed_ids:
            edges = bank.node_adj_scope_edges.get(sid, [])
            ops += len(edges)
            for se in edges:
                if se.relation == "REVISE_SAME_SCOPE":
                    continue
                peer_id = se.dst_node_id if se.src_node_id == sid else se.src_node_id
                if peer_id in seen:
                    continue
                peer = bank.nodes.get(peer_id)
                if not peer or peer.support_bit != 1 or not peer.temporal_active:
                    continue
                if se.relation in ("CONFLICT", "COEXIST_DISJOINT", "SUBSUME_EXCEPTION"):
                    if peer_id not in priority_peers:
                        priority_peers.append(peer_id)
                elif se.relation == "OVERLAP_COEXIST":
                    if peer_id not in normal_peers:
                        normal_peers.append(peer_id)

        expanded: list[str] = []
        truncated = False
        # Strictly enforce `cfg.conflict_reserved_budget`: priority peers (CONFLICT / DISJOINT / SUBSUME)
        # get first claim up to full `budget`; non-priority `OVERLAP_COEXIST` peers may occupy at most
        # `max(0, budget - reserved)` slots so priority capacity is explicitly enforced.
        reserved = min(budget, max(0, self.cfg.conflict_reserved_budget))
        normal_cap = max(0, budget - reserved)

        for pid in priority_peers:
            if len(expanded) >= budget:
                truncated = True
                break
            seen.add(pid)
            expanded.append(pid)

        normal_added = 0
        for pid in normal_peers:
            if pid in seen:
                continue
            if len(expanded) >= budget or normal_added >= normal_cap:
                truncated = True
                break
            seen.add(pid)
            expanded.append(pid)
            normal_added += 1

        return expanded, ops, truncated
