"""du-dhg: Unified Dual-Layer Defeasible Scope Hypergraph + Provenance Memory Engine."""
from __future__ import annotations

from .agent_fallback import GraphSearchEnv, MultiTurnGraphAgent
from .assembler import DecisionBriefingAssembler, resolve_non_collateral_unit_text
from .bm25 import SimpleBM25, query_centered_snippet, tokenize
from .config import DUDHGConfig
from .llm_clients import (
    LocalBM25Reranker,
    LocalHashEmbedder,
    OpenAIChatClient,
    RetrieverServiceClient,
    VLLMClient,
    extract_json_object,
)
from .maintenance import (
    MaintenanceReport,
    evaluate_hyperedge,
    narrow_atom_condition,
    propagate_from_atoms,
    recompute_node,
    retract_atom,
)
from .retriever import DualChannelGraphRetriever, RetrievalResult
from .schema import (
    AtomicFact,
    DUDHGBank,
    ConditionalNode,
    RawUnit,
    ScopeEdge,
    StateEdge,
    SupportHyperedge,
    atom_premise_fingerprint,
    canonicalize_slot,
    infer_topic_bucket,
)
from .scope_algebra import (
    AdjudicationResult,
    ScopeAdjudicator,
    SemanticScopeComparator,
    classify_scope_relation,
    decide_node_pair_relation,
    recall_scope_candidates,
    rule_based_scope_match,
)
from .writer import DUDHGWriter

__all__ = [
    "AdjudicationResult",
    "AtomicFact",
    "DUDHGWriter",
    "DUDHGBank",
    "DUDHGConfig",
    "ConditionalNode",
    "DualChannelGraphRetriever",
    "GraphSearchEnv",
    "LocalBM25Reranker",
    "LocalHashEmbedder",
    "MaintenanceReport",
    "MultiTurnGraphAgent",
    "OpenAIChatClient",
    "RawUnit",
    "RetrievalResult",
    "RetrieverServiceClient",
    "DecisionBriefingAssembler",
    "ScopeAdjudicator",
    "ScopeEdge",
    "SimpleBM25",
    "StateEdge",
    "SupportHyperedge",
    "VLLMClient",
    "classify_scope_relation",
    "decide_node_pair_relation",
    "evaluate_hyperedge",
    "extract_json_object",
    "narrow_atom_condition",
    "propagate_from_atoms",
    "query_centered_snippet",
    "recompute_node",
    "resolve_non_collateral_unit_text",
    "retract_atom",
    "rule_based_scope_match",
    "tokenize",
]
