# du-dhg — Dual-Layer Defeasible Scope Hypergraph + Provenance Memory

A **Training-Free First** (with modular Training-Based escalation hooks) external long-term memory system designed for **Implicit Requirement Mining (Implicit Preferences + Objective Constraints) and Dynamic Applicability Maintenance** in long-horizon LLM QA.

This repository unifies:
1. **Non-Destructive L0/L1 Provenance & Revocation Layer**: immutable read-only archive, provenance-rich rich provenance (`interaction_type` / `owner` / `rationale` / `forbidden_scope` / `triggers`), speaker-name self-consistency guard, Reranker logit single-target revocation, Dual-Channel Max-Fusion retrieval, end-of-context Decision Briefing, and an optional 4-tool multi-turn search fallback.
2. **Upper Defeasible Scope Hypergraph Layer (Mode-A)**:
   - **Same-turn independent atomic fact layer** (`V_atom`) preventing collateral deletion of sibling facts;
   - **Bounded seed-fixed 1–2 projection hop pre-write bridging** via filtered canonical anchor hubs (`V_hub`), strictly capped at `<= K_r + K_r^2` candidates per seed template;
   - **Upper conditional preference/constraint layer** (`V_cons`) backed by **AND/OR derivational hyperedges** (`E_dep`) with deterministic boolean qualification bits $B_h \in \{0,1\}$, node activity $B_v = \bigvee_h B_h$, strongest qualified support score $c(v) = \max_{h: B_h=1} \hat{p}_h$ (strictly `0.0` when no qualified support survives), and $O(|\text{affected}|)$ inverted-index local retraction;
   - **Five-way Scope Relation Graph** (`E_rel`: `COEXIST_DISJOINT`, `SUBSUME_EXCEPTION`, `OVERLAP_COEXIST`, `REVISE_SAME_SCOPE`, `CONFLICT`) + **Three-state Conflict-First `ScopeMatch` Adjudicator**;
   - **Built-in De-Black-Boxed Same-Pool Ablation**: switch cleanly between `raw_rag`, strong non-graph multi-key flat baseline `3b_group`, and typed 1-hop graph expansion `arm_4_graph` over the exact same bank, seeds, adjudicator, and expansion budget.

---

## Repository Layout

```text
du-dhg/
├── README.md
├── pyproject.toml
├── requirements.txt
├── du_dhg/
│   ├── config.py           # Env-driven configuration (vLLM / OpenAI / Retriever / K_r caps / gates)
│   ├── schema.py           # L0 RawUnit, L1 AtomicFact + V_hub, L2 ConditionalNode, E_dep, E_rel, E_state
│   ├── scope_algebra.py    # 5-way scope algebra, anti-spurious split guard, 3-state ScopeMatch, Conflict-First Adjudicator
│   ├── maintenance.py      # Deterministic AND/OR hyperedge propagation, non-collateral retraction, partial narrowing
│   ├── bm25.py             # Bilingual (English + CJK) zero-dependency Okapi BM25 & query-centered snippet
│   ├── llm_clients.py      # Stdlib HTTP clients (vLLM / OpenAI / Retriever) + deterministic offline backends
│   ├── prompts.py          # Training-Free structured prompts (Atomic Writer, Bridge Verifier, ScopeMatch, Reader)
│   ├── writer.py           # Mode-A DUDHGWriter (dual lookup, provenance guards, bounded bridging, scope linking, AND/OR update)
│   ├── retriever.py        # DualChannelGraphRetriever (`raw_rag` vs `3b_group` vs `arm_4_graph` under locked budget)
│   ├── assembler.py        # Zero-LLM-cost non-collateral evidence renderer + End-of-Context Decision Briefing
│   └── agent_fallback.py   # Optional 4-tool multi-turn graph search agent (Hook 3)
├── eval/
│   ├── run_ablation_demo.py# Zero-GPU runnable end-to-end demo & `raw_rag` / `3b_group` / `arm_4_graph` comparison
│   └── run_benchmark.py    # Zero-leakage benchmark CLI for PersonaMem-v2 / PAL-Bench / LoCoMo-Plus
└── tests/
    ├── test_case1_hotel_scope.py
    ├── test_case2_demo_retraction.py
    ├── test_scope_algebra.py
    └── test_provenance_guards_and_ablation.py
```

---

## Quickstart (Zero-Dependency Offline Verification)

No GPU, API keys, or third-party packages are required to verify the entire graph engine, scope algebra, AND/OR maintenance, and controlled ablation:

```bash
# Run full offline test suite
python3 -m unittest discover -s tests -v

# Run end-to-end case study & ablation demo (Hotel Scope + Demo E Retraction)
python3 -m eval.run_ablation_demo
```

---

## Running on GPU Server (8B Backbone + Qwen3 Retriever, Training-Free)

```bash
export MEMORY_VLLM_HOST="127.0.0.1"
export MEMORY_VLLM_PORTS="19508"
export MEMORY_VLLM_MODEL="qwen"
export MEMORY_RETRIEVER_URL="http://127.0.0.1:19107"

# Run controlled comparison over a JSONL benchmark slice
python3 -m eval.run_benchmark \
  --input path/to/eval_cases.jsonl \
  --out-dir outputs/run_8b_arm4 \
  --backend vllm \
  --arm arm_4_graph \
  --log-writer-traces
```

Swap `--arm 3b_group` or `--arm raw_rag` to execute paired same-pool ablations under identical budgets.

---

## Training-Free → Training-Based Escalation Hooks

If 8B Training-Free diagnostics reveal a model capability bottleneck on a specific submodule:
1. **Hook 1 — Offline Writer Distillation**: enable `--log-writer-traces` with a strong teacher API (`--backend api`) to export verified `(prompt, JSON)` triples for 8B LoRA SFT while keeping online inference 100% Training-Free.
2. **Hook 2 — Lightweight Read-Time Scope Classifier**: pass any fine-tuned `0.5B–1.5B` classifier into `ScopeAdjudicator(scope_matcher_fn=...)` while keeping the downstream Reader frozen.
3. **Hook 3 — Multi-Turn Search RL**: use `MultiTurnGraphAgent.run()` step trajectories (`trace`, `seen_sids`) as rollout logs for 2-stage GRPO if zero-anchor cross-topic recall remains a bottleneck.
