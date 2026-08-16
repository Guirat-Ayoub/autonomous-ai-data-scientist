[autonomous_ai_data_scientist_README.md](https://github.com/user-attachments/files/31114564/autonomous_ai_data_scientist_README.md)
# Autonomous AI Data Scientist

A multi-agent AI system that performs an end-to-end data science workflow — problem-type detection, leakage-safe model training and comparison, task-appropriate evaluation, SHAP-based explainability, RAG-grounded research, and a synthesized final report — orchestrated by an LLM-driven Supervisor that dynamically decides which agents to invoke, rather than following a fixed pipeline.

## Why this exists

Most "automated ML" projects either hide everything behind `.fit()`/`.predict()` calls or run a fixed sequence of steps regardless of the task. This project does neither: every ML/DL component is implemented from first principles (leakage-safe splitting, a from-scratch PyTorch training loop, manual SHAP interpretation), and the orchestration layer is a genuine supervisor architecture — an LLM reasons over pipeline state and decides which specialist agent to call next, including correctly skipping agents (like research) that aren't warranted for a given task.

## Architecture

```
User provides: CSV path + target column
        |
        v
Supervisor Agent (LLM) — reads state, decides next step
        |
   ------------------------------------------------------
   |          |            |              |             |
Data       ML          Evaluation    Explainability   Research
Analysis   Training     Agent         Agent            Agent
   |          |            |              |             |
   ------------------------------------------------------
        |
        v
   (loops back to Supervisor after each agent, until Supervisor
    decides the report is ready)
        |
        v
Final structured report — problem type, best model, metrics,
key SHAP features, explanation with limitations, research
findings, grounded recommended actions
```

Every non-Supervisor node is a plain, unconditional edge back to the Supervisor — this hub-and-spoke shape is what allows genuinely dynamic routing (skipping agents when not needed) instead of a fixed sequential chain.

## What's implemented, phase by phase

| Phase | Component | Status |
|---|---|---|
| 1 | Config (Pydantic `BaseSettings`) + structured logging | Complete |
| 2 | Agent loop fundamentals, built from scratch (no framework) | Complete |
| 3 | Data Agent — deterministic profiling + rule-based problem-type detection, LLM-synthesized caveats | Complete |
| 4 | Feature Engineering — leakage-safe `fit`/`transform` split, enforced at the code level | Complete |
| 5 | ML Agent — Logistic Regression, Random Forest, XGBoost with CV + grid search, proper train/val/test discipline | Complete |
| 6 | Evaluation Agent — task-appropriate metrics via dispatch pattern | Complete |
| 7 | Explainability Agent — SHAP in probability space, LLM-synthesized business explanation with mandatory limitations statement | Complete |
| 8 | Deep Learning Agent — rule-based DL-vs-classical decision, from-scratch PyTorch training loop (tensors through backprop), early stopping with best-checkpoint restoration | Complete |
| 9 | RAG / Research Agent — local embeddings, chunked retrieval, citation-required answers with confidence calibration | Complete |
| 10 | Report Agent — synthesizes all prior outputs into one grounded final report | Complete |
| 12 | Supervisor Agent — LLM-driven dynamic routing, empirically validated to correctly skip unnecessary agents | Complete |
| 15 | MLOps — MLflow experiment tracking (params + metrics per model run) | Complete, with a documented trade-off (see Limitations) |
| 19 | Agent evaluation — automated harness checking Supervisor routing correctness | Complete, single scenario (see Limitations) |

**Not implemented**, deliberately, per the project's "don't build ahead of need" principle: Backend/Frontend/Database (scoped out at project start), multiclass/regression evaluators (no dataset to validate against yet), DL Explainability via Integrated Gradients (deferred since the validated best model is classical, not deep learning, for the tested dataset), time-series and image extensions.

## Key architectural decisions, and why

- **Deterministic computation where possible, LLM reasoning layered strictly on top.** Problem-type detection, feature scaling, metric computation, and speech-pace calculations are all plain Python — not because LLMs can't do arithmetic, but because deterministic code is faster, cheaper, and cannot hallucinate a wrong answer. The LLM's role throughout is synthesis and judgment, never raw computation.
- **LLM-driven routing only where genuine judgment is required.** The Supervisor uses LLM-based routing (a real judgment call: "is this report good enough, or is research warranted?") — a deliberate contrast to simpler, fully deterministic routing patterns, used when the decision genuinely can't be reduced to a fixed rule.
- **Leakage prevention enforced structurally, not just by convention.** `FeatureEngineer.transform()` raises a `RuntimeError` if called before `fit()` — making a common, serious ML mistake a code-level impossibility rather than a discipline to remember.
- **Every explanation includes its own limitations.** The Explainability Agent's output schema has a required `limitations` field — SHAP values are explicitly, structurally prevented from being presented as proof of causation.
- **The Research Agent is instructed to say "I don't know" when appropriate**, and does so in practice — verified directly during development, where a genuinely out-of-scope question correctly returned a low-confidence, honest non-answer rather than a fabricated one.

## Tech stack

- **LangGraph** — supervisor-pattern orchestration, hub-and-spoke routing with shared state
- **LangChain** — structured output, message handling
- **Google Gemini API** (free tier, `gemini-3.1-flash-lite`) — all agent reasoning
- **scikit-learn, XGBoost** — classical ML
- **PyTorch** — deep learning, implemented from tensors up (no high-level training abstraction)
- **SHAP** — model explainability
- **sentence-transformers, Chroma** — local, free embeddings and vector storage for RAG
- **MLflow** — experiment tracking
- **Pydantic** — schema validation throughout, for both LLM structured output and application configuration

## Project structure

```
.
├── configs/
│   └── settings.py            # centralized, validated configuration
├── state.py                    # shared LangGraph state schema
├── graph.py                     # Supervisor + node wiring
├── agents/
│   ├── supervisor.py             # routing decision logic
│   ├── pipeline_nodes.py          # execution logic per agent
│   ├── explainability_agent.py
│   └── research_agent.py
├── tools/
│   ├── data_tools.py               # loading, profiling, problem-type detection
│   ├── data_splitting.py
│   ├── feature_engineering.py       # leakage-safe fit/transform
│   ├── ml_training.py
│   ├── model_comparison.py
│   ├── evaluation_tools.py
│   ├── explainability_tools.py
│   └── dl_decision.py
├── deep_learning/
│   ├── tabular_dataset.py
│   ├── tabular_model.py
│   └── train_tabular.py
├── rag/
│   └── ingestion.py
├── schemas/                     # Pydantic schemas per agent's structured output
├── tests/
│   └── agent_evaluation.py       # automated Supervisor routing checks
├── notebooks/                   # exploratory/test scripts, not production code
├── data/                        # local datasets (gitignored)
└── rag_sources/                 # documents for RAG ingestion
```

## Setup

1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Get a free Google Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey), add it to `.env`:
   ```
   GOOGLE_API_KEY=your_key_here
   TAVILY_API_KEY=your_key_here
   ```

3. Place a target CSV in `data/` (developed and tested against the Telco Customer Churn dataset).

4. Run the full Supervisor-orchestrated pipeline:
   ```
   python -m notebooks.03_supervisor_test
   ```

5. View tracked experiments:
   ```
   mlflow ui
   ```

6. Run the agent evaluation suite:
   ```
   python -m tests.agent_evaluation
   ```

## Example result (Telco Customer Churn)

Given the dataset (~7,000 rows, ~4,900 after train/val/test split), the system correctly determined that deep learning was not warranted (rule: fewer than 5,000 training rows), selected Logistic Regression over Random Forest and XGBoost (val AUC 0.86 vs 0.84 and 0.86 respectively, with Logistic Regression winning on precision/recall balance), and produced a final report with recommendations grounded directly in real SHAP feature contributions (tenure, contract type, monthly charges) and the actual confusion matrix (44.7% false-negative rate at the default threshold, correctly flagged as a business-relevant trade-off).

## Limitations, stated honestly

- **MLflow model-artifact logging is not implemented.** `mlflow.sklearn.log_model()` triggered two separate, unrelated environment-specific failures during development (`torchvision` missing via a `skops`→`transformers` transitive import, then a `skops` security-trust rejection for XGBoost model types). Parameter and metric tracking work correctly and are the actual deliverable of this phase; full model versioning was scoped out rather than fought through, and is a legitimate next step.
- **The agent evaluation suite has a single test scenario.** It proves the evaluation *mechanism* works and validates one real, correct Supervisor routing decision — it is not a comprehensive test suite. Expanding scenario coverage (different problem types, cases where research plausibly should be triggered) is the natural next step.
- **Deep learning was validated on a dataset where it wasn't expected to win.** The from-scratch PyTorch training loop is proven functional (including catching and correctly explaining a real overfitting episode observed during development), but has not been tested on a dataset large/complex enough for DL to plausibly outperform classical ML.
- **No multiclass or regression evaluators yet.** Only binary classification has been implemented and tested, since that's what the validation dataset required; the evaluator dispatch pattern is designed to extend cleanly to these when needed.
- **No loop-guard on the Supervisor beyond LangGraph's `recursion_limit`.** The Supervisor's routing rules are directive enough that this hasn't caused an issue in testing, but a dedicated step counter in state would be a more robust safeguard for production use.

## What this project demonstrates

Multi-agent supervisor architecture with genuine LLM-driven dynamic routing (not a disguised fixed pipeline); leakage-safe ML engineering enforced at the code level; a from-scratch PyTorch training loop with real, observed overfitting and correction; SHAP explainability with correct probability-space interpretation and enforced causal-limitation disclosure; RAG with demonstrated anti-hallucination discipline; experiment tracking; and an automated agent-behavior evaluation harness — plus the ability to explain, honestly, every trade-off and workaround made along the way.
