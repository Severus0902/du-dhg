# DU-DHG v4 — Dual-Layer Defeasible Scope Hypergraph for Long-Term Implicit Requirement Memory

[![Unit & Adversarial Tests](https://img.shields.io/badge/tests-36%2F36%20passing-brightgreen)](#current-verified-metrics--experimental-status)
[![Gate 0 Audit](https://img.shields.io/badge/Gate%200%20Infra-GO%20(tag%20gate0--v3.4)-blue)](#current-verified-metrics--experimental-status)
[![Zero External Deps](https://img.shields.io/badge/offline%20core-Python%203.9%2B%20stdlib-informational)](#quickstart-zero-gpu-offline-verification)

**DU-DHG (Dual-Layer Defeasible Scope Hypergraph)** is a **Training-Free First** external long-term memory framework for **Implicit Requirement Mining (Hard Constraints + Soft Preferences) and Dynamic Applicability Maintenance** in long-horizon multi-session LLM interaction.

---

## 1. Research Problem & Core Tension

### Two-Stage Decoupled Formulation
Given legal visible multi-session history $H_t^{\text{vis}}$ (finished dialogue sessions and cutoff-gated behavior logs, strictly excluding current-session dialogue, future logs, and hidden personas) and an underspecified surface query $(q_t, c_t)$, DU-DHG decouples memory state activation from fixed-reader task execution under dual offline/online budgets $(B_{\text{off}}, B_{\text{on}})$ amortized across queries ($Q \gg 1$):

$$\hat{M}_t = \mathcal{F}_{\text{mem}}\bigl(H_t^{\text{vis}},\ q_t,\ c_t;\ B_{\text{off}}, B_{\text{on}}\bigr) = \bigl(\mathcal{A}_t,\ \mathcal{U}_t,\ \mathcal{K}_t\bigr), \qquad \hat{y}_t = \text{Reader}\bigl(q_t,\ c_t,\ \hat{M}_t\bigr)$$

- $\mathcal{A}_t$: Active, evidence-backed implicit requirements (hard constraints & soft preferences, excluding retracted/expired items and third-party traits);
- $\mathcal{U}_t$: Unbound conditional branches when multiple valid scenario-scoped rules exist but $(q_t, c_t)$ does not uniquely bind the scenario;
- $\mathcal{K}_t$: Unresolved same-dimension conflicts lacking explicit override provenance (surfaced for clarification rather than silently overwritten by recency).

### Two Coupled Challenges
1. **Challenge 1 (Pre-Write Consolidation vs. Budget Pollution)**: Surface queries suffer severe lexical gaps against dispersed premises; moving synthesis to write-time risks offline cost explosion and off-topic derived summaries flooding the tight online token budget $B_{\text{on}}$.
2. **Challenge 2 (Open-Domain Scope Ambiguity & Non-Local Invalidation)**: Once write-time abstraction/derivation exists, dynamic updates trigger three failure modes—open-domain false conflicts vs. sparse graphs when using brittle slot dictionaries, same-turn collateral deletion, and stale derived *"ghost memories"* when an underlying premise is retracted or partially narrowed.

---

## 2. DU-DHG v4 Slim Architecture (4 First-Principles Modules)

$$\mathcal{G}_t = \bigl(\mathcal{V}_{\text{raw}},\ \mathcal{V}_{\text{atom}},\ \mathcal{V}_{\text{rule}},\ \mathcal{E}_{\text{dep}},\ \mathcal{E}_{\text{rel}}\bigr)$$

### Module 1 · Minimal 7-Field Atoms + Integer `version`-Locked AND/OR State Machine
- **L0 Read-Only Raw Archive ($\mathcal{V}_{\text{raw}}$)**: Permanent verbatim dialogue turns & behavior logs; never rewritten.
- **L1 Minimal 7-Field Atomic Facts ($\mathcal{V}_{\text{atom}}$)** (`du_dhg/schema.py`):
  $$a = \bigl(\text{raw\_id},\ \text{owner}\in\{\text{self},\text{other}\},\ \text{kind}\in\{\text{hard\_constraint},\text{soft\_preference},\text{fact},\text{retraction}\},\ \text{proposition},\ \text{scope},\ \text{anchors},\ (\text{status},\ \text{version})\bigr)$$
  Same-turn facts split into independent atoms so updates never collaterally delete sibling facts. `retracted` is strictly irreversible (cannot be resurrected by narrowing); any partial narrowing increments `version += 1`.
- **Version-Locked AND/OR Dependency Hyperedges ($\mathcal{E}_{\text{dep}}$)** (`du_dhg/maintenance.py`):
  Each hyperedge locks creation-time premise integer versions $h = (\{(a, \text{ver}_a)\}_{a \in G_h} \to v,\ \hat{p}_h)$. On any retraction or partial narrowing, local inverted-index recomputation runs a **single deterministic formula**:
  $$B_h = \mathbb{I}\!\left[\forall (a, \text{ver}_a)\in h:\ \text{status}(a)=\text{active}\ \land\ \text{version}(a)=\text{ver}_a\right], \qquad B_v = \bigvee_{h \in \mathcal{E}_{\text{in}}(v)} B_h, \qquad c(v) = \begin{cases}\max_{h: B_h=1}\hat{p}_h & B_v=1 \\ 0 & B_v=0\end{cases}$$
  - **Four invariants hold automatically**: (i) retraction deterministically invalidates dependent hyperedges; (ii) partial narrowing (including same-value proposition rewrites or omitted predicates) automatically **fails closed** ($B_h=0$) unless explicitly re-verified via `reverify_fn`; (iii) intact OR alternative support groups survive with exact score recomputation and zero in-place corruption of shared OR nodes; (iv) L0 rendering (`du_dhg/assembler.py`) outputs verbatim `raw.text` iff every atom in that turn has `status=="active" and version==1`, else renders **only surviving active atoms' latest propositions** (zero collateral deletion, zero stale raw leakage).

### Module 2 · Session-Window Batch Writing + Bounded 1–2 Hop Pre-Write Bridging
- **Session/Window Batch Ingestion (`DUDHGWriter.ingest_session`)** (`du_dhg/writer.py`): Packs consecutive turns into `<= 6,000`-char (~1.5K–2K token) windows for single-call extraction—cutting offline write LLM calls by **5×–8×** while preserving cross-turn coreference (`ingest_unit` retained for streaming/unit tests).
- **Bounded 1–2 Hop Bridging**: Fixed-seed candidate discovery through stopword-filtered anchor hubs ($\le K_r + K_r^2$ candidates), constrained by a **single window-level global verification cap** (`bridge_global_verify_cap`) and **fail-closed premise validation** (citing any unseen/inactive atom rejects the entire derived conclusion).

### Module 3 · Decoupled Coarse Recall + `SemanticScopeComparator` (Zero Hardcoded Slot Dictionaries)
- **Step A · Coarse Recall (`recall_scope_candidates`)** (`du_dhg/scope_algebra.py`): Unions `Dense Top-M` ($M=5$) $\cup$ shared canonical anchors within the same `owner`, avoiding brittle slot-table sparsity.
- **Step B · Comparable Dimension Gate + 5-Way Scope Algebra (`SemanticScopeComparator`)**:
  1. First filters orthogonal facets as **`ORTHOGONAL`** (e.g., *bedtime 22:00* vs. *wake time 07:00*; *work start 09:30* vs. *max 2 meetings/day*)—preventing false conflicts without hardcoded synonym tables.
  2. Classifies comparable pairs into `MERGE_SUPPORT`, `COEXIST_DISJOINT`, `SUBSUME_EXCEPTION`, `OVERLAP_COEXIST`, `REVISE_SAME_SCOPE`, `CONFLICT`, or `UNKNOWN`, enforcing **verbatim grounded provenance** (`is_provenance_grounded`) before accepting `COEXIST_DISJOINT` or `SUBSUME_EXCEPTION`.

### Module 4 · Dual-Channel Retrieval, Conflict-First Adjudication, & Same-Pool Ablation
- **Dual-Channel Entry + Derived Relevance Isolation** (`du_dhg/retriever.py`): Single-atom rules use `max(L0, L2)` Max-Fusion; multi-premise derived rules are scored strictly by their own L2 proposition/trigger rerank score + relevance floor so off-topic summaries cannot crowd out direct facts.
- **Typed 1-Hop Expansion & Reserved Priority Budget**: Expands `CONFLICT / COEXIST_DISJOINT / SUBSUME_EXCEPTION` first under `conflict_reserved_budget`, keeping `REVISE_SAME_SCOPE` for provenance only.
- **Exact Final Token Budget & End-of-Context Decision Briefing** (`du_dhg/assembler.py`): Enforces real tokenizer budgets (`1.5K / 3K / 6K` tokens) verified on the **complete concatenated evidence string**, reserving space for the end-of-context Decision Briefing (`Active Hard`, `Active Soft`, `Unresolved Conflicts`, `Conditional Branches`, `Withdrawn`, `Third-Party`).
- **De-Black-Boxed Same-Pool Ablation Matrix**:
  - `raw_rag` (zero-Writer Dense+BM25+Rerank) → `3a_no_bridge_graph` → `3b_group` (flat multi-key grouping over the **byte-identical `DUDHGBank`**, identical seeds, identical `shared_pairwise` `ScopeAdjudicator`) → `arm_4_graph` (typed 1-hop `ScopeEdge` expansion + priority budget protection).

---

## 3. Current Verified Metrics & Experimental Status

We strictly separate **deterministic engineering/audit verification**, **controlled paired dynamic stress results**, and **exploratory small-batch pilot numbers** (formal GPU `Qwen3-8B` + `Qwen3-4B-Retriever` 60+60 / full-benchmark runs are next on the GPU host).

### A. Gate 0 Evaluation Infrastructure Audit — **VERDICT: GO** (frozen tag `gate0-v3.4` @ `0d23d0d`)
- **Offline Unit & Adversarial Test Suite**: **`36 / 36` PASS (`0.147s`)** covering Hotel disjoint/unbound/hybrid scope, Demo E bounded bridge + S18 partial narrowing + OR retention, all 6 simulated vLLM strict token failure modes (precheck overflow, `/tokenize` failure, `200→90` & zero-tolerance `200→195` mismatch, missing server `max_model_len`, missing `usage`, `finish_reason=length` separation), content-addressed cache isolation, unbypassable PAL/Persona quarantine, official PAL RR `official_single` 2-requirement G-Score Judge, strict duplicate-key/multi-answer MCQ parser, and DU-DHG v4 modules.
- **Official PAL-Set Full 826-Topic Verification**:
  - Exact `datetime` dual-cutoff comparison (`18:00 == 18:00:00`) cleanly separates `strict` vs. `inclusive` snapshots on **`161 / 826`** topics (including **`11 / 60`** in the original dev split), with **`0`** equal-timestamp logs admitted in `strict`;
  - Restores all prior finished `query` sessions on **`576 / 826`** topics (`40 / 60` dev topics), with **`0`** current-session dialogue leakage across all 826 topics.

### B. Paired Dynamic Evolution Stress Suite (`eval/dynamic_stress_suite.py`, 120 Pairs / Zero-GPU Reproducible)
| Dynamic Stress Class | Pairs | DU-DHG v4 (`arm_4_graph`) | Flat Control (`3b_group`, same bank) | Key Metric / Cost Observation |
|---|---:|---:|---:|---|
| **1. Multi-Scope Disjoint & Unbound / Hybrid** *(tight budget=1)* | 30 | **100.0%** | 0.0% | `arm_4_graph` avg **`4.0` ops** vs. `3b_group` `10.0` ops (priority typed edge prevents noise crowd-out) |
| **2. Parent-Child `SUBSUME_EXCEPTION` Override + Inheritance** | 30 | **100.0%** | — | Single-slot child override + 100% unrelated parent slot inheritance |
| **3. Cross-Session AND Bridge + Same-Value Narrowing + Non-Collateral** | 30 | **100.0%** | — | Ghost retraction **100%**, same-turn sibling retention **100%**, stale raw L0 leak **0%**, anti-resurrection **100%** |
| **4. Dual-OR Alternative Survival & Shared OR Node Protection** | 30 | **100.0%** | — | OR survival + exact score recompute **100%**, shared OR corruption **0%**, all-failed retraction **100%** |

### C. Exploratory Small-Batch Training-Free Pilot *(Engineering Smoke-Test Only — NOT Formal GPU Main Table)*
Executed earlier via isolated `flash` subagents under locked `<= 5,500`-char online budget on 6 PAL-Bench users (`0000`–`0005`, permanently quarantined from holdout!) and 6 stratified PersonaMem-v2 32K cases (`1538, 2450, 1094, 627, 2368, 3153`, permanently quarantined from holdout!):
- **PersonaMem-v2 32K (6 cases)**: `Query-Only 4/6 (66.7%)`, `BM25-RAG 4/6 (66.7%)`, `DU-DHG 5/6 (83.3%)` (`5/5` excluding locally flagged contradiction `#2368`, pending upstream SHA-256 verification on networked GPU host).
- **PAL-Bench RR (6 users, blinded G-Score)**: `BM25-RAG 50.00` vs. `DU-DHG 66.67` (`+16.67`; note: `N=6` exhibited single-pass judge variance and tied `3b_group` on static snapshots while cutting expansion ops; formal `Qwen3-8B` + `Qwen3-4B-Retriever` `N>=60` Gate 0 & Gate 2 runs on the GPU host are required for publication conclusions).

---

## 4. Repository Layout

```text
du-dhg/
├── README.md
├── pyproject.toml
├── requirements.txt
├── du_dhg/
│   ├── config.py             # Env-driven config (vLLM / OpenAI / Retriever / budgets / caps)
│   ├── schema.py             # L0 RawUnit, L1 7-field AtomicFact (versioned), L2 ConditionalNode, E_dep, E_rel, E_state
│   ├── maintenance.py        # Unified version-locked AND/OR local maintenance & anti-resurrection guards
│   ├── scope_algebra.py      # Coarse Recall (`Dense Top-M U anchors`), SemanticScopeComparator, 3-state ScopeMatch
│   ├── writer.py             # DUDHGWriter: `ingest_session()` batching, `ingest_unit()`, bounded 1-2 hop bridging
│   ├── retriever.py          # DualChannelGraphRetriever (`raw_rag` / `3b_group` / `arm_4_graph`, shared_pairwise)
│   ├── assembler.py          # Version-aware non-collateral L0 renderer, exact final token packing, Decision Briefing
│   ├── bm25.py               # Zero-dependency bilingual (EN + CJK) Okapi BM25
│   ├── llm_clients.py        # Stdlib HTTP clients with port pinning, `/v1/models` max_len, `/tokenize`, usage tracking
│   ├── prompts.py            # Session Batch Writer, Semantic Scope Comparator, Bridge Verifier, Reader prompts
│   └── agent_fallback.py     # Optional 4-tool multi-turn graph search fallback
├── eval/
│   ├── splits.py             # Exact datetime PAL dual-cutoff loader, unbypassable quarantine, `#2368` SHA-256 audit
│   ├── run_benchmark.py      # End-to-end Gate 0 / Gate 2 runner (strict tokens, content cache, PAL RR G-Score, MCQ)
│   ├── dynamic_stress_suite.py # 120-pair Paired Dynamic Evolution Stress Suite (Contribution 3)
│   ├── run_ablation_demo.py  # Zero-GPU walkthrough (Hotel Scope + Demo E Retraction)
│   ├── prepare_pilot_data.py # Zero-leakage pilot data builder
│   └── run_pilot_engine.py   # True same-pool offline engine replay
└── tests/
    ├── test_case1_hotel_scope.py
    ├── test_case2_demo_retraction.py
    ├── test_scope_algebra.py
    ├── test_provenance_guards_and_ablation.py
    ├── test_v32_codex_audit_fixes.py
    ├── test_v33_round2_audit_fixes.py
    ├── test_v34_final_go_gate.py
    └── test_v4_slim_architecture.py
```

---

## 5. Quickstart (Zero-GPU Offline Verification)

```bash
# 1. Run full 36-test suite (Gate 0 guards + Gate 2 semantics + DU-DHG v4)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# 2. Run 120-pair Paired Dynamic Evolution Stress Suite
PYTHONDONTWRITEBYTECODE=1 python3 -m eval.dynamic_stress_suite --pairs-per-class 30

# 3. Run Hotel Scope + Demo E case-study walkthrough
PYTHONDONTWRITEBYTECODE=1 python3 -m eval.run_ablation_demo
```

---

## 6. GPU Server Deployment & Execution (Route A: Gate 0 → Gate 2)

After cloning onto your GPU host, you can run Gate 0 either directly on `main` (100% Gate 0 compatible) or on the exact Codex-certified Gate 0 tag `git checkout gate0-v3.4`:

```bash
# Configure local vLLM (Qwen3-8B, enable_thinking=False) & Qwen3-4B Retriever service
export MEMORY_VLLM_HOST="127.0.0.1"
export MEMORY_VLLM_PORTS="19508"
export MEMORY_VLLM_MODEL="Qwen/Qwen3-8B"
export MEMORY_RETRIEVER_URL="http://127.0.0.1:19107"
export OPENAI_API_KEY="<your-judge-key>"

# Step 1 (Gate 0 — Networked Host): Verify pinned PersonaMem-v2 #2368 SHA-256 against frozen digests
python3 -c "import json; from eval.splits import verify_personamem_upstream_row; print(json.dumps(verify_personamem_upstream_row(2368), indent=2))"

# Step 2 (Gate 0 — Baseline Calibration on Frozen 60 PersonaMem-v2 32K, strict token & MCQ guards)
python3 -m eval.run_benchmark \
  --input data/persona_60_visible.jsonl \
  --gold data/persona_60_gold.json \
  --allowed-manifest data/persona_60_manifest.json \
  --out-dir outputs/gate0_persona_3k \
  --backend vllm \
  --benchmark persona \
  --split holdout \
  --task-mode mcq \
  --arms query_only,full_context,bm25_rag,raw_rag \
  --evidence-token-budget 3000 \
  --context-window 40960 \
  --strict-token-check

# Step 3 (Gate 0 — PAL-Bench RR with Official Single-Response Judge & Dual Cutoff)
python3 -m eval.run_benchmark \
  --input data/pal_60_strict_visible.jsonl \
  --gold data/pal_60_gold.json \
  --allowed-manifest data/pal_60_manifest.json \
  --quarantine-manifest data/pal_quarantine.json \
  --out-dir outputs/gate0_pal_strict_3k \
  --backend vllm \
  --judge-backend api \
  --judge-model gpt-4o-2024-08-06 \
  --pal-judge-protocol official_single \
  --benchmark pal \
  --split holdout \
  --task-mode pal_rr \
  --arms query_only,full_context,bm25_rag,raw_rag \
  --evidence-token-budget 3000 \
  --context-window 40960 \
  --strict-token-check \
  --run-blind-judge

# Step 4 (Gate 2 — DU-DHG v4 Same-Pool Ablation with Session Batching + Semantic Comparator)
python3 -m eval.run_benchmark \
  --input data/persona_60_visible.jsonl \
  --gold data/persona_60_gold.json \
  --allowed-manifest data/persona_60_manifest.json \
  --bank-cache-dir outputs/bank_cache_v4 \
  --out-dir outputs/gate2_v4_persona_3k \
  --backend vllm \
  --benchmark persona \
  --split holdout \
  --task-mode mcq \
  --arms raw_rag,3a_no_bridge_graph,3b_group,arm_4_graph \
  --ingest-mode session \
  --use-semantic-comparator \
  --evidence-token-budget 3000 \
  --context-window 40960 \
  --strict-token-check
```

### Optional Training-Based Escalation Hooks (Triggered Only If 8B Diagnostics Prove Necessary)
1. **Hook 1 (Offline Writer Distillation)**: Pass `--log-writer-traces` with a strong teacher API (`--backend api`) to export verified writer traces for 8B LoRA SFT while keeping online inference 100% Training-Free.
2. **Hook 2 (Lightweight Read-Time Scope Classifier)**: Inject a fine-tuned `0.5B–1.5B` matcher into `ScopeAdjudicator(scope_matcher_fn=...)` with the downstream Reader frozen.
3. **Hook 3 (4-Tool Multi-Turn Search Fallback)**: Enable `MultiTurnGraphAgent` (`du_dhg/agent_fallback.py`) for zero-anchor cross-topic recovery.
