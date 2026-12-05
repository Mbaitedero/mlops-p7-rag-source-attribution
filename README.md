<div align="center">

# Source Ledger

### Source attribution in a support RAG with Shapley values

*Which passage did the answer really come from?*

[![CI](https://github.com/Mbaitedero/mlops-p7-rag-source-attribution/actions/workflows/ci.yml/badge.svg)](https://github.com/Mbaitedero/mlops-p7-rag-source-attribution/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)
![Pipeline](https://img.shields.io/badge/pipeline-DVC%20%2B%20MLflow-945dd6)

MLOps final project, subject 7 · ENSA Fès, ISDIA3, 2026/2027
Muhammed John · Allah N'duigum Japhet

</div>

<!-- Add a screenshot of the demo here once captured:
<p align="center"><img src="docs/source-ledger.png" alt="Source Ledger demo" width="900"></p>
-->

---

## Contents

1. [Overview](#overview)
2. [Key results](#key-results)
3. [Quick start](#quick-start)
4. [The Source Ledger demo](#the-source-ledger-demo)
5. [How it works](#how-it-works)
6. [API reference](#api-reference)
7. [Reproducing the experiments](#reproducing-the-experiments)
8. [Repository layout](#repository-layout)
9. [Testing and CI](#testing-and-ci)
10. [Optional: a real LLM](#optional-a-real-llm)
11. [Limits](#limits)
12. [Reference](#reference)

---

## Overview

A RAG assistant shows sources under its answers, but **citing a passage does not prove the answer depends on it**.

This project builds a small customer support RAG for [Smartara](https://smartara.co) and answers three questions:

| Question | Approach |
|---|---|
| How much does each retrieved passage really contribute to an answer? | Shapley values over the retrieved passages, computed exactly and with three approximations (Leave One Out, Monte Carlo, KernelSHAP) |
| Can we detect an answer that no passage supports? | An alert when the total contribution `v(N) − v(∅)` falls below a threshold tuned on a held-out split |
| Can the displayed citations be trusted? | Comparison of the bot's top 3 citations against the passages that actually carried the answer |

Everything is reproducible: data, code and parameters are versioned, the experiments run in about 20 seconds on a CPU, and a web demo shows the attribution live.

## Key results

Measured on the test split.

| Result | Value |
|---|---|
| Monte Carlo (8 permutations) vs exact, k = 8 | ~49 generator calls instead of 256 · Spearman **0.85** · top passage agrees **95%** |
| Hallucination alert, `v(N) − v(∅) < 0.58` | **8%** false positives · **9%** false negatives |
| Citations by rank (top 3) vs real sources | precision **0.37** |
| Sources holding at least 20% of the Shapley contribution | precision **0.95** · recall **0.95** |

In short: the bot's own citations are right about a third of the time, while Shapley attribution recovers the real sources 95% of the time and flags unsupported answers with single-digit error rates.

## Quick start

**Requirements:** Python 3.10 to 3.13.

```bash
git clone https://github.com/Mbaitedero/mlops-p7-rag-source-attribution.git
cd mlops-p7-rag-source-attribution

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

The embedding model (`sentence-transformers/all-MiniLM-L6-v2`, 90 MB) downloads on first use. To run offline, copy it to `models/all-MiniLM-L6-v2/`; it is used first when present.

Then start the demo:

```bash
uvicorn app.server:app --port 8000
# open http://localhost:8000
```

Or with Docker:

```bash
docker build -t smartara-attribution .
docker run --rm -p 8000:8000 smartara-attribution
```

## The Source Ledger demo

An interactive page that traces any answer back to the passages that produced it.

**What it shows**

| Section | Content |
|---|---|
| **Verdict** | `Grounded`, `Unsupported` or `Stale source`, with the total contribution against the alert line |
| **Answer** | The bot's answer, each copied sentence tagged with its source, and uncited text marked as having no source |
| **Citation check** | For each citation, the share of the answer that page really carried |
| **Evidence ledger** | A waterfall from the answer written with no passages to the final answer, one passage at a time |
| **Method comparison** | Two attribution methods side by side, with Spearman correlation and top-passage agreement |

**Controls and features**

- Method: exact, Leave One Out, Monte Carlo (8 permutations), KernelSHAP (32 coalitions), switchable live
- Number of retrieved passages `k` from 4 to 8, and an option to search outdated pages as if the index was never cleaned
- Question history for the session
- Copy a text summary, or export the page to PDF
- English / French interface, dark / light theme, presentation mode for projecting

**Demo cases.** Six prepared cases open from the sidebar, or directly with `http://localhost:8000/#<id>`:

| Id | Case | What it demonstrates |
|---|---|---|
| `healthy` | Healthy answer | Two pages say the same thing: Shapley splits the credit, the citations do not |
| `stale` | Outdated page | The answer is grounded, but in an old policy still present in the index |
| `removed` | Key passage missing | The page that answers was removed; the bot stretches a loose sentence |
| `oos` | Out of scope | Nothing in the FAQ covers the topic; a confident, partly invented answer |
| `nothing` | Nothing relevant | No sentence comes close; the whole answer is made up |
| `blind` | Known blind spot | Wrong but copied from a real page: attribution sees a grounded answer, no alert |

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Retriever<br/>MiniLM, top k]
    R --> G[Generator<br/>extractive]
    G --> A[Answer + 3 citations]
    R --> S[Shapley game<br/>players = k passages]
    G --> S
    S --> V["v(N) − v(∅)"]
    V --> D{Below threshold?}
    D -- yes --> U[Unsupported]
    D -- no --> T{Top source outdated?}
    T -- yes --> ST[Stale source]
    T -- no --> OK[Grounded]
```

- **Corpus** (`data/corpus/faq.jsonl`). 74 passages from smartara.co (FAQ, terms, refund and privacy pages, services, products) and the knowledge base of Smartara's current chatbot. 16 passages are not on the site and are marked `illustrative`. 9 are `outdated` versions of a current page, used only to build the misleading cases.
- **Questions** (`data/questions/`). 50 questions with a reference answer and gold passages (30 tune, 20 test), plus 12 out-of-scope questions.
- **Retriever.** all-MiniLM-L6-v2, cosine similarity over "title. text", top k. The gold passage is in the top 8 for 100% of questions.
- **Generator.** Extractive and deterministic: it copies the sentences closest to the question. When the context does not hold the answer, it invents, like an LLM that will not say "I don't know": either a loose sentence stretched with a made-up claim (`blend`) or a fully made-up answer (`fallback`). It cites the top 3 retrieved passages.
- **Game.** The players are the k passages and `v(S)` is the quality of the answer generated from `S` only. `sim_ref` compares it to the reference answer (evaluation). `sim_full` compares it to the final answer; it needs no reference and is used for the alert, the citations and the demo. Every coalition is generated once and cached.
- **Alert.** `v(N) − v(∅)` below a threshold picked on the tune split, plus a "stale source" rule when the top contributing passage is marked outdated.

## API reference

The demo is a FastAPI server with two endpoints.

### `GET /api/presets`

Returns the alert threshold and the six demo cases.

### `POST /api/ask`

| Field | Type | Default | Description |
|---|---|---|---|
| `question` | string (≤ 300) | `""` | Free-text question. Ignored when `preset` is set |
| `k` | integer, 2 to 8 | `8` | Number of retrieved passages |
| `method` | `exact` · `loo` · `monte_carlo` · `kernel_shap` | `exact` | Attribution method |
| `archived` | boolean | `false` | Also search outdated pages |
| `preset` | string or null | `null` | Id of a demo case |

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who owns the code once the project is finished?", "k": 6, "method": "monte_carlo"}'
```

The response contains the answer and its sentence-level sources, per-passage contributions (`phi`, plus `phi_exact` for reference), the verdict (`grounded`, `unsupported` or `stale`), the total `v(N) − v(∅)`, the alert threshold, the number of generator calls, and, for approximate methods, the Spearman correlation and top-passage agreement against exact.

## Reproducing the experiments

```bash
python -m ragattr.run_all     # 3 experiments → reports/results, figures → reports/figures (~20 s on CPU)
dvc repro                     # same, but only when data, code or params.yaml changed
pytest -q                     # 15 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/rapport_attribution.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db    # browse the runs
```

`make all`, `make test` and `make demo` do the same on Linux, macOS or Git Bash.

Every setting (k, generator thresholds, budgets, seeds) lives in `params.yaml`. The DVC pipeline in `dvc.yaml` links data, code and parameters to results, metrics and figures. No DVC remote is configured: after cloning, regenerate the outputs with `dvc repro`.

The full write-up is in `reports/Rapport_Projet7_Attribution_Sources_RAG.pdf` (French) and in the commented notebook `notebooks/rapport_attribution.ipynb`.

## Repository layout

```
params.yaml                  every setting (k, generator thresholds, budgets, seeds)
dvc.yaml                     pipeline: data + code + params → results, metrics, figures
src/ragattr/
  corpus.py retriever.py generator.py embed.py game.py utility.py
  attribution/               exact.py loo.py monte_carlo.py kernel_shap.py
  scenarios.py detector.py metrics.py
  experiments/               fidelity.py detection.py (alert + citations) llm_bonus.py (optional)
  run_all.py figures.py
app/                         FastAPI server + static UI (no framework)
data/                        corpus and questions
notebooks/                   commented notebook (French)
reports/                     report (docx, pdf), results, figures
tests/                       pytest
.github/workflows/ci.yml     ruff + pytest on every push
```

## Testing and CI

15 tests cover the Shapley axioms (efficiency, symmetry, null player), determinism, the coalition cache and the failure scenarios. Linting uses `ruff`. Both run on every push through GitHub Actions.

```bash
pytest -q
ruff check .
```

## Optional: a real LLM

The generator can be replaced by a local model to check that the findings carry over.

```bash
ollama pull llama3.2
python -m ragattr.experiments.llm_bonus     # 10 questions, k = 4, exact vs LOO / MC / KernelSHAP
```

## Limits

- The extractive generator is a controlled lab where provenance is known. With an LLM, every coalition is a model call, so exact Shapley becomes expensive and approximations matter.
- Embedding similarity is a coarse utility function.
- Shapley says **where** an answer came from, not **whether that source is right**: an outdated or off-topic passage that was used is "well attributed". This is the `blind` demo case.

## Reference

Nematov et al., *Source Attribution in Retrieval-Augmented Generation*, [arXiv:2507.04480](https://arxiv.org/abs/2507.04480), 2025.
