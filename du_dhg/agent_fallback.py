"""Optional 4-Tool Multi-Turn Memory Search Fallback (Graph & Scope Trace).

Activated only when single-shot Dual-Channel + 1-Hop Graph Expansion encounters
zero-anchor cross-topic queries or insufficient recall. Also serves as Training-Based
Escalation Hook 3 (logging complete visible_sids & step traces for 2-stage GRPO).
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .bm25 import SimpleBM25, query_centered_snippet
from .config import DUDHGConfig
from .llm_clients import extract_json_object
from .schema import DUDHGBank

TOOLS_4 = ("search_l2_graph", "search_l1_raw", "trace_and_peek", "finalize_briefing")

AGENT_SYSTEM_PROMPT = """You are a zero-leakage multi-turn memory search agent navigating a Dual-Layer Defeasible Memory Graph.
Available tools (call ONE tool per turn as JSON `{{"thought": "...", "tool": "...", "args": {{...}}}}`):
1. `search_l2_graph`: args `{{"query": "...", "top_k": 6}}` — search atomic facts & upper conditional nodes (with scope & status).
2. `search_l1_raw`: args `{{"query": "...", "top_k": 6}}` — search immutable L0 raw turns (query-centered snippets).
3. `trace_and_peek`: args `{{"ids": ["U001" or "C0001"], "window": 1}}` — traverse hyperedge premises, 5-way scope edges, state edges, and ±1 neighbor turns.
4. `finalize_briefing`: args `{{"use_ids": ["U001"], "exclude_items": []}}` — stop and hand curated IDs to downstream reader.
Max search steps: {max_steps}."""


class GraphSearchEnv:
    """4-tool execution environment over `DUDHGBank`."""

    def __init__(self, bank: DUDHGBank, cfg: DUDHGConfig | None = None):
        self.bank = bank
        self.cfg = cfg or DUDHGConfig()
        self.raw_texts = [u.text for u in bank.raw_units]
        self.idx_by_sid = {u.source_id: i for i, u in enumerate(bank.raw_units)}
        self.raw_bm25 = SimpleBM25(self.raw_texts)
        self.node_list = list(bank.nodes.values())
        self.node_bm25 = SimpleBM25([n.search_text() for n in self.node_list]) if self.node_list else None

    def execute_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        args = args if isinstance(args, dict) else {}
        if tool == "search_l2_graph":
            return self.tool_search_l2_graph(str(args.get("query", "")), int(args.get("top_k", 6)))
        if tool == "search_l1_raw":
            return self.tool_search_l1_raw(str(args.get("query", "")), int(args.get("top_k", 6)))
        if tool == "trace_and_peek":
            raw_ids = args.get("ids") or args.get("id") or []
            if isinstance(raw_ids, str):
                raw_ids = [raw_ids]
            return self.tool_trace_and_peek(raw_ids, int(args.get("window", 1)))
        return {"ok": False, "text": f"Unknown tool: {tool}", "returned_sids": []}

    def tool_search_l2_graph(self, query: str, top_k: int = 6) -> dict[str, Any]:
        if not self.node_list or self.node_bm25 is None:
            return {"ok": True, "text": "(No upper conditional nodes indexed.)", "returned_sids": []}
        scores = self.node_bm25.scores(query)
        order = sorted(range(len(self.node_list)), key=lambda i: -scores[i])[: max(1, min(top_k, 10))]
        lines = [f"=== L2 Graph Search ({query!r}) ==="]
        sids: list[str] = []
        for rank, i in enumerate(order, 1):
            n = self.node_list[i]
            n_sids = self.bank.source_ids_for_node(n.node_id)
            sids.extend(n_sids)
            lines.append(
                f"{rank}. [{n.node_id} | B_v={n.support_bit} | c={n.support_score:.2f} | slot={n.slot} | "
                f"scope={n.scope} | src={','.join(n_sids)}] {n.proposition}"
            )
        return {"ok": True, "text": "\n".join(lines), "returned_sids": list(dict.fromkeys(sids))}

    def tool_search_l1_raw(self, query: str, top_k: int = 6) -> dict[str, Any]:
        if not self.bank.raw_units:
            return {"ok": True, "text": "(Empty archive.)", "returned_sids": []}
        scores = self.raw_bm25.scores(query)
        order = sorted(range(len(self.bank.raw_units)), key=lambda i: -scores[i])[: max(1, min(top_k, 10))]
        lines = [f"=== L1 Raw Search ({query!r}) ==="]
        sids: list[str] = []
        for rank, i in enumerate(order, 1):
            u = self.bank.raw_units[i]
            sids.append(u.source_id)
            snip = query_centered_snippet(u.text, query, max_chars=self.cfg.agent_l1_snippet_chars)
            lines.append(f"{rank}. [{u.source_id} | bm25={scores[i]:.2f}] {snip}")
        return {"ok": True, "text": "\n".join(lines), "returned_sids": sids}

    def tool_trace_and_peek(self, ids: list[str], window: int = 1) -> dict[str, Any]:
        lines = [f"=== Trace & Peek ({ids}) ==="]
        returned_sids: list[str] = []
        win = max(0, min(window, 1))

        for rid in ids[: self.cfg.agent_peek_max_ids]:
            if rid in self.bank.nodes:
                node = self.bank.nodes[rid]
                lines.append(f"Node {rid}: {node.proposition} (B_v={node.support_bit}, c={node.support_score:.2f}, scope={node.scope})")
                for hid in self.bank.node_to_hyperedges.get(rid, []):
                    h = self.bank.hyperedges[hid]
                    lines.append(f"  Hyperedge {hid} (B_h={h.qualified_bit}, p={h.confidence:.2f}): premises={h.premise_atom_ids}")
                    for aid in h.premise_atom_ids:
                        a = self.bank.atoms.get(aid)
                        if a:
                            returned_sids.append(a.source_id)
                            lines.append(f"    Atom {aid} [{a.source_id} | {a.status}]: {a.proposition}")
                for se in self.bank.node_adj_scope_edges.get(rid, []):
                    lines.append(f"  ScopeEdge: {se.src_node_id} --[{se.relation}]--> {se.dst_node_id} ({se.reason})")
            elif rid in self.idx_by_sid:
                c_idx = self.idx_by_sid[rid]
                for idx in range(max(0, c_idx - win), min(len(self.bank.raw_units), c_idx + win + 1)):
                    u = self.bank.raw_units[idx]
                    returned_sids.append(u.source_id)
                    lines.append(f"- [{u.source_id}] {u.text[:350]}")

        return {"ok": True, "text": "\n".join(lines), "returned_sids": list(dict.fromkeys(returned_sids))}


class MultiTurnGraphAgent:
    """Adaptive 4-tool agent loop with strict zero-leakage and trajectory logging."""

    def __init__(self, generate_fn: Callable[..., tuple[str, str]], cfg: DUDHGConfig | None = None):
        self.generate_fn = generate_fn
        self.cfg = cfg or DUDHGConfig()

    def run(self, env: GraphSearchEnv, user_query: str, max_steps: int | None = None) -> dict[str, Any]:
        budget = max_steps or self.cfg.agent_max_steps
        sys_prompt = AGENT_SYSTEM_PROMPT.format(max_steps=budget)
        history = [f"Current User Query:\n{user_query}"]
        trace: list[dict[str, Any]] = []
        seen_sids: list[str] = []
        final_args: dict[str, Any] = {"use_ids": [], "exclude_items": []}

        for step in range(1, budget + 1):
            raw_out, _ = self.generate_fn(
                "\n\n".join(history) + f"\n\n[Step {step}/{budget}] Output JSON tool call:",
                system=sys_prompt,
                temperature=0.0,
                max_tokens=500,
                json_mode=True,
            )
            obj = extract_json_object(raw_out) or {}
            tool = str(obj.get("tool", "")).strip()
            args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
            if tool == "finalize_briefing":
                final_args = {"use_ids": args.get("use_ids") or [], "exclude_items": args.get("exclude_items") or []}
                trace.append({"step": step, "tool": tool, "args": final_args})
                break
            obs = env.execute_tool(tool, args)
            for s in obs.get("returned_sids") or []:
                if s not in seen_sids:
                    seen_sids.append(s)
            trace.append({"step": step, "tool": tool, "args": args, "returned_sids": obs.get("returned_sids", [])})
            history.append(
                f"Step {step} Action: {json.dumps({'tool': tool, 'args': args}, ensure_ascii=False)}\n"
                f"Step {step} Observation:\n{obs.get('text', '')[:self.cfg.agent_max_observation_chars]}"
            )

        if not final_args["use_ids"]:
            final_args["use_ids"] = seen_sids[: self.cfg.agent_max_use_ids]

        return {"trace": trace, "seen_sids": seen_sids, "final_args": final_args}
