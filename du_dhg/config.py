"""Environment-driven configuration for du-dhg (DU-DHG + Provenance).

Zero hardcoded secrets or machine paths. Supports both Training-Free execution
(local vLLM / OpenAI-compatible API + Retriever service) and offline deterministic
testing with zero GPU or third-party dependencies.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_int_list(raw: str, default: list[int]) -> list[int]:
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return [int(x) for x in vals] if vals else list(default)


@dataclass
class DUDHGConfig:
    """Unified configuration for Writer (Mode A), Maintenance, Dual-Channel Retriever,
    Read-Time Arms (`3b-group` vs `arm_4_graph`), Assembler, and optional 4-Tool Agent.
    """

    # Local OpenAI-compatible vLLM servers (e.g., Qwen3-8B / Qwen2.5-7B-Instruct)
    vllm_host: str = field(default_factory=lambda: os.getenv("MEMORY_VLLM_HOST", "127.0.0.1"))
    vllm_ports: list[int] = field(
        default_factory=lambda: _parse_int_list(os.getenv("MEMORY_VLLM_PORTS", "19508"), [19508])
    )
    vllm_model: str = field(default_factory=lambda: os.getenv("MEMORY_VLLM_MODEL", "qwen"))
    enable_thinking: bool = False

    # Optional external strong teacher LLM API (for upper-bound check / writer distillation traces)
    api_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    api_model: str = field(default_factory=lambda: os.getenv("MEMORY_TEACHER_MODEL", "gpt-4.1"))

    # Local Codex CLI backend (for zero-GPU local Mac experiments via `codex exec`)
    codex_bin: str = field(default_factory=lambda: os.getenv("CODEX_BIN", "codex"))
    codex_home: str | None = field(default_factory=lambda: os.getenv("CODEX_HOME") or None)
    codex_model: str | None = field(default_factory=lambda: os.getenv("CODEX_MODEL") or None)
    codex_reasoning_effort: str = field(default_factory=lambda: os.getenv("CODEX_REASONING_EFFORT", "low"))
    codex_timeout: int = 180

    # Embedding + Reranker HTTP service (e.g., Qwen3-Embedding-4B + Qwen3-Reranker-4B)
    retriever_url: str = field(default_factory=lambda: os.getenv("MEMORY_RETRIEVER_URL", "http://127.0.0.1:19107"))

    # --- Write-time Provenance & Precision Revocation Gates (precision-first revocation) ---
    prewrite_top_atoms: int = 6
    prewrite_recent_l1: int = 2
    prewrite_max_l1_candidates: int = 6
    revoke_gate_top1: float = 1.5
    revoke_gate_top2: float = 2.8
    revoke_fallback_gate: float = 1.8
    supersede_gate: float = 1.8

    # --- Module 2: Session/Window Batch Writing & Bounded 1-2 Hop Bridging ---
    session_batch_max_chars: int = 6000   # ~1.5K-2K token window per batch writer call (5x-8x fewer calls)
    bridge_enabled: bool = True
    bridge_kr: int = 4                    # max 1-hop neighbors per seed per template
    bridge_max_hops: int = 2              # 1 or 2 projection hops
    bridge_global_verify_cap: int = 12    # hard cap on verification calls per ingested unit/session window
    bridge_min_support_conf: float = 0.55

    # --- Module 3: Decoupled Coarse Recall + 1-to-M Batched Decomposed Semantic Scope Comparator ---
    scope_recall_top_m: int = 5           # Dense Top-M union shared anchors within same owner
    scope_recall_min_sim: float = 0.15    # Minimum cosine similarity for dense peer recall
    scope_comparator_batch_size: int = 8  # Max peers per 1-to-M batched LLM comparator call (~10x fewer calls)
    scope_comparator_use_batch: bool = True
    use_semantic_scope_comparator: bool = False  # True for live LLM comparator; False uses deterministic offline rules

    # --- Read-time Retrieval & Controlled Comparison (`3b-group` vs `arm_4_graph`) ---
    dense_top_n: int = 30
    seed_top_k: int = 8
    expansion_budget: int = 12            # identical online expansion budget for 3b-group & arm_4_graph
    conflict_reserved_budget: int = 4     # reserved slots so CONFLICTED / unbound branches are never dropped
    final_top_k: int = 10
    max_context_chars: int = 12000
    max_context_tokens: int | None = None  # Optional real token evidence budget (e.g. 1500 / 3000 / 6000)

    # --- Assemble-time Decision Briefing ---
    briefing_max_active: int = 6
    briefing_max_branches: int = 4
    briefing_max_conflicts: int = 4
    briefing_max_withdrawn: int = 3
    briefing_max_non_user: int = 3
    withdrawn_keep_max_rank: int = 4
    withdrawn_keep_min_score: float = 1.0

    # --- Optional 4-Tool Multi-Turn Agent Fallback ---
    agent_max_steps: int = 5
    agent_max_observation_chars: int = 3600
    agent_max_use_ids: int = 6
    agent_max_exclude_items: int = 6
    agent_peek_max_ids: int = 2
    agent_l1_snippet_chars: int = 480

    # --- Telemetry & Training-Based Escalation Hooks ---
    log_writer_traces: bool = False
    log_scope_traces: bool = False
