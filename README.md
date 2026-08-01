# Enterprise Server Failure Prediction

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/ML-LightGBM-0078D4?logo=lightgbm)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen.svg)](#testing)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue.svg)](#testing)

> ML-powered predictive maintenance for enterprise server fleets across global data centers.

Predict server failures **before they happen** using time-series metrics, unstructured logs, and maintenance history. Built to reduce downtime by 40%+, generalize across client environments, and deliver predictions in under 5 seconds per server.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Demo Results](#demo-results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Interactive Dashboard](#interactive-dashboard)
- [Usage Guide](#usage-guide)
- [Synthetic Data Generation](#synthetic-data-generation)
- [Data Format](#data-format)
- [Configuration Reference](#configuration-reference)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Evaluation Methodology](#evaluation-methodology)
- [Rigorous Evaluation (LOCO)](#rigorous-evaluation-loco)
- [Testing](#testing)
- [For Senior / Principal Reviewers](#for-senior--principal-reviewers)
- [Design Decisions](#design-decisions)
- [Limitations & Future Work](#limitations--future-work)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements an end-to-end **predictive maintenance** pipeline for IT consulting firms managing multi-tenant infrastructure at scale. It ingests continuous monitoring data from thousands of servers across multiple clients and data centers, engineers multi-modal features, trains a gradient-boosted classifier, and outputs per-server failure probabilities with risk levels.

| Capability | Detail |
|---|---|
| Scale | 10 clients · 5–20 data centers each · 5,000+ servers per client |
| Data modalities | Time-series metrics · text logs · maintenance events |
| Model | LightGBM with per-client environment adaptation |
| Interface | CLI scripts + interactive Streamlit dashboard |
| Missing data | Robust to up to 25% missing logs |

---

## Problem Statement

An IT consulting company manages infrastructure for **10 global clients**. Each client operates:

| Dimension | Scale |
|---|---|
| Data centers | 5 – 20 per client |
| Servers | 5,000+ per client |
| Monitoring | Continuous, 24/7 |

### Available Data

| Source | Type | Examples |
|---|---|---|
| Memory usage | Time-series (numerical) | CPU/memory utilization % |
| Disk I/O | Time-series (numerical) | Read/write throughput (MB/s) |
| Network latency | Time-series (numerical) | Round-trip time (ms) |
| Error logs | Unstructured (text) | Connection timeouts, OOM errors |
| Crash logs | Unstructured (text) | Segfaults, unhandled exceptions |
| Maintenance records | Categorical (event-based) | Patches, hardware replacements |

### Requirements & Constraints

| Goal / Constraint | Target |
|---|---|
| Downtime reduction | ≥ **40%** |
| Cross-client generalization | Must work across different environments |
| Auto-adaptation | New infrastructure setups supported |
| Missing log tolerance | Up to **25%** |
| Prediction latency | **< 5 seconds** per server |

---

## Key Features

- **Multi-modal feature engineering** — rolling time-series stats, TF-IDF text features, maintenance encoding
- **Missing data robustness** — median imputation, missingness indicators, LightGBM native NA handling
- **Cross-client generalization** — client-agnostic z-score normalization
- **Per-client adaptation** — incremental LightGBM fine-tuning with weighted ensemble blending
- **Business-aware evaluation** — downtime reduction metrics, not just classification accuracy
- **Fast inference** — ~0.05s per server (100× under the 5s budget)
- **Synthetic data generator** — realistic demo data with embedded failure precursors
- **Interactive Streamlit dashboard** — fleet overview, server explorer, drill-down charts, CSV export

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         DATA SOURCES                             │
│  Memory Metrics │ Disk I/O │ Latency │ Error Logs │ Crash Logs   │
│                 Maintenance Records │ Labels (will_fail)          │
└──────────────────────────┬───────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FEATURE ENGINEERING                           │
│  Rolling stats · TF-IDF logs · Maintenance encoding · Imputation │
└──────────────────────────┬───────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                   BASE MODEL (LightGBM)                          │
└──────────────────────────┬───────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│              ENVIRONMENT ADAPTER (per client)                    │
│  Weighted ensemble: 30% client model + 70% base model            │
└──────────────────────────┬───────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  Output: failure_probability │ risk_level │ prediction_time      │
└──────────────────────────────────────────────────────────────────┘
```

```mermaid
flowchart TD
    A[Raw Monitoring Data] --> B[Preprocessor]
    B --> C[Time-Series Features]
    B --> D[Text Log Features]
    B --> E[Maintenance Features]
    C --> F[Feature Pipeline]
    D --> F
    E --> F
    F --> G[LightGBM Base Model]
    G --> H{Client Adapted?}
    H -->|Yes| I[Ensemble Prediction]
    H -->|No| J[Base Prediction]
    I --> K[Risk Assessment]
    J --> K
    K --> L[Dashboard / Alerts]
```

---

## Demo Results

> **Important:** In-sample demo metrics are optimistic. For credible evaluation, use **Leave-One-Client-Out (LOCO)** — see [Rigorous Evaluation](#rigorous-evaluation-loco).

Running `python3 scripts/run_demo.py` (in-sample, synthetic data):

| Metric | In-sample demo | Target |
|---|---|---|
| Downtime reduction | ~85% | ≥ 40% |
| Inference latency (max) | ~0.06s | < 5s |

---

## Rigorous Evaluation (LOCO)

Held-out client evaluation with leakage controls, baselines, and ablations:

```bash
python3 scripts/evaluate_rigorous.py --clients 6 --servers-per-dc 25
```

**Sample results** (6 clients, synthetic data v2 with client drift + false precursors):

| Metric | LOCO mean ± std | Rule baseline |
|---|---|---|
| F1 | **0.891 ± 0.041** | 0.161 |
| Recall | **0.895** | 0.105 |
| ROC-AUC | **0.984** | 0.716 |
| Downtime reduction | **~77%** | — |

**Ablation impact (LOCO F1):**

| Variant | F1 | Δ vs full |
|---|---|---|
| Full model | 0.891 | — |
| No text logs | 0.507 | **−0.384** |
| Metrics only | 0.519 | **−0.372** |
| No maintenance | 0.898 | +0.008 |

**Key takeaways for reviewers:**
- LightGBM significantly outperforms rule-based alerting
- Text log features are critical (−38% F1 when removed)
- Per-client variance exists — not a single magic number
- Threshold tuned via cost-sensitive optimization on validation clients

Full protocol: [docs/evaluation.md](docs/evaluation.md) · Architecture: [docs/architecture.md](docs/architecture.md)

---

## Installation

### Prerequisites

- **Python 3.9+**
- **pip** (use `python3 -m pip` on macOS if `pip` is not on PATH)

### Clone & Install

```bash
git clone https://github.com/Prayagxraj/enterprise-server-failure-prediction.git
cd enterprise-server-failure-prediction
python3 -m pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Numerical computation |
| `pandas` | ≥ 2.0 | Data manipulation |
| `scikit-learn` | ≥ 1.3 | TF-IDF, metrics, preprocessing |
| `lightgbm` | ≥ 4.0 | Gradient boosted classifier |
| `joblib` | ≥ 1.3 | Model serialization |
| `pyyaml` | ≥ 6.0 | Configuration loading |
| `streamlit` | ≥ 1.28 | Interactive dashboard |
| `plotly` | ≥ 5.18 | Dashboard charts |

---

## Quick Start

Run each command separately:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_demo.py
python3 scripts/train.py
python3 scripts/predict.py --model-dir models/saved
python3 scripts/evaluate_rigorous.py --clients 6 --servers-per-dc 25
python3 -m pytest tests/ -v
```

The demo generates synthetic data, trains the model, adapts to all clients, evaluates performance, and saves artifacts to `models/saved/`.

---

## Interactive Dashboard

Launch the Streamlit dashboard:

```bash
python3 -m streamlit run scripts/dashboard.py --server.port 8505
```

Or use the helper script:

```bash
bash scripts/start_dashboard.sh
```

Open **http://localhost:8505** in your browser, then click **Train & Run** in the sidebar.

> **Tip:** If you see a different app (e.g. another Streamlit project on port 8501), specify an explicit port with `--server.port 8505`.

| Tab | Description |
|---|---|
| **Fleet Overview** | KPIs, risk distribution, downtime reduction, client breakdown |
| **Server Explorer** | Filter by client/risk/probability, sortable table, CSV export |
| **Server Detail** | Failure gauge, metric sparklines, error & crash logs |
| **Model Performance** | F1, latency, confusion matrix, feature importance |

**Sidebar controls:** clients, servers per DC, alert threshold, train/load model.

---

## Usage Guide

### Full Demo

```bash
python3 scripts/run_demo.py
```

### Train a Model

```bash
# Synthetic data
python3 scripts/train.py
python3 scripts/train.py --clients 5 --servers-per-dc 100

# Real CSV data
python3 scripts/train.py --data-dir data/raw --output models/saved
```

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | — | Directory with CSV files |
| `--output` | `models/saved` | Model output path |
| `--clients` | `10` | Clients (synthetic mode) |
| `--servers-per-dc` | `50` | Servers per datacenter |

### Run Predictions

```bash
# All servers
python3 scripts/predict.py --model-dir models/saved

# Single server
python3 scripts/predict.py --model-dir models/saved \
  --client-id 0 --datacenter-id 1 --server-id 5

# Export JSON
python3 scripts/predict.py --model-dir models/saved --output predictions.json
```

### Programmatic API

```python
from src.pipeline import ServerFailurePipeline

pipeline = ServerFailurePipeline()
data = pipeline.generate_data(num_clients=10, servers_per_datacenter=50)
pipeline.train(data)
pipeline.adapt_to_clients(data)

predictions = pipeline.predict(data)
high_risk = predictions[predictions["failure_probability"] >= 0.75]

pipeline.save("models/saved")
```

---

## Synthetic Data Generation

By default the project uses **`ServerDataGenerator`** (`src/data/generator.py`) to create realistic demo data — no external dataset required.

### Hierarchy

```
Clients (default: 10)
  └── Data centers (5–20 per client, random)
        └── Servers (default: 50 per datacenter)
              └── 24 hours of hourly metrics + logs + label
```

### Per-server generation logic

For each server, the generator:

1. **Assigns a client profile** — memory/disk/latency offsets so each client behaves differently
2. **Decides server fate:**
   | Outcome | Probability | Description |
   |---|---|---|
   | `will_fail=True` | 3–7% | Server fails within 6h horizon |
   | `false_precursor` | 12% of healthy | Looks like failing but won't |
   | `weak_signal` | 25% of failing | Subtle/hard-to-detect failure signs |
   | Normal | remainder | Standard operating metrics |

3. **Generates 5 outputs:**

| Output | Content |
|---|---|
| **metrics** | 24h hourly: memory %, disk I/O, network latency (+ 25% missing values) |
| **error_logs** | Template-based messages (`OOM`, `timeout`, `disk error`, …) |
| **crash_logs** | Template-based crashes (`segfault`, `core dumped`, …) — last 6h only |
| **maintenance** | 0–4 past events (patches, hardware replacement, …) |
| **labels** | Binary `will_fail` target per server |

### Failure signal pattern

Failing servers get **rising trends** in the last 24 hours:

```
Memory:  55% → 60% → 68% → 74% → 81% → 87%  ↑
Disk I/O: 320 → 380 → 450 → 520 → 610 → 720  ↑
Latency:  12ms → 15 → 22 → 31 → 45 → 68     ↑
Error logs: 10–50 messages
Crash logs: 1–8 messages (strong signal) or 0–3 (weak)
```

False precursors mimic this pattern at **reduced strength** but `will_fail=0` — tests model precision.

### Usage

```python
from src.data.generator import ServerDataGenerator

gen = ServerDataGenerator(
    num_clients=10,
    servers_per_datacenter=50,
    lookback_hours=24,
    missing_rate=0.25,
    seed=42,
)
data = gen.generate()
# data keys: metrics, error_logs, crash_logs, maintenance, labels
```

Or via CLI:

```bash
python3 scripts/run_demo.py          # generates + trains + evaluates
python3 scripts/evaluate_rigorous.py # generates + LOCO evaluation
```

> **Note:** Synthetic data embeds failure patterns by design. Use **LOCO evaluation** for credible metrics — not in-sample demo scores.

---

Place these CSV files in your `--data-dir` folder:

<details>
<summary><strong>metrics.csv</strong> — hourly server metrics</summary>

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Observation time |
| `client_id` | int | Client ID |
| `datacenter_id` | int | Datacenter ID |
| `server_id` | int | Server ID |
| `memory_usage_pct` | float | Memory % (0–100) |
| `disk_io_mbps` | float | Disk I/O (MB/s) |
| `network_latency_ms` | float | Latency (ms) |

</details>

<details>
<summary><strong>error_logs.csv</strong> / <strong>crash_logs.csv</strong></summary>

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Log time |
| `client_id` | int | Client ID |
| `datacenter_id` | int | Datacenter ID |
| `server_id` | int | Server ID |
| `message` | string | Log text |

</details>

<details>
<summary><strong>maintenance.csv</strong></summary>

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Event time |
| `client_id`, `datacenter_id`, `server_id` | int | Identifiers |
| `maintenance_type` | string | Event type |
| `duration_hours` | float | Duration |

</details>

<details>
<summary><strong>labels.csv</strong></summary>

| Column | Type | Description |
|---|---|---|
| `client_id`, `datacenter_id`, `server_id` | int | Identifiers |
| `server_key` | string | e.g. `client0_dc1_srv5` |
| `timestamp` | datetime | Label time |
| `will_fail` | int | 1 = failure within horizon, 0 = healthy |

</details>

---

## Configuration Reference

Edit `config.yaml` to tune the pipeline:

| Section | Key settings |
|---|---|
| `data` | clients, lookback hours, missing log rate |
| `model` | LightGBM hyperparameters |
| `features` | rolling windows, TF-IDF size |
| `inference` | latency budget, risk thresholds |
| `adaptation` | client fine-tuning weight |
| `evaluation` | downtime reduction target |

---

## Project Structure

```
enterprise-server-failure-prediction/
├── config.yaml                 # Pipeline configuration
├── requirements.txt            # Dependencies
├── README.md
├── .gitignore
├── .streamlit/config.toml      # Dashboard theme
│
├── src/
│   ├── pipeline.py             # End-to-end orchestration
│   ├── config.py
│   ├── data/                   # Generator, loader, preprocessor
│   ├── features/               # Time-series, text, maintenance
│   ├── models/                 # Predictor, adapter, baselines
│   └── evaluation/             # LOCO, calibration, downtime metrics
│
├── scripts/
│   ├── run_demo.py             # Full demo (in-sample)
│   ├── train.py                # Training
│   ├── predict.py              # Inference
│   ├── dashboard.py            # Streamlit UI
│   ├── evaluate_rigorous.py    # LOCO + baselines + ablations
│   └── start_dashboard.sh      # Dashboard launcher
│
├── docs/
│   ├── evaluation.md           # Evaluation protocol
│   └── architecture.md         # Production architecture
│
├── .github/workflows/ci.yml    # CI: tests + LOCO smoke
│
├── tests/
│   ├── test_pipeline.py        # Core pipeline tests
│   └── test_rigorous_eval.py   # LOCO, leakage, baselines
│
└── models/saved/               # Generated at runtime (gitignored)
```

---

## How It Works

1. **Preprocessing** — median imputation + missing indicators for up to 25% gaps
2. **Features** — 814+ features: rolling stats, TF-IDF logs, maintenance history, stress scores
3. **Training** — global LightGBM on all clients with balanced class weights
4. **Adaptation** — per-client fine-tuning blended 30/70 with base model
5. **Risk levels** — low · medium · high · critical based on failure probability

| Probability | Risk | Suggested Action |
|---|---|---|
| 0.00 – 0.25 | Low | Monitor |
| 0.25 – 0.50 | Medium | Review logs |
| 0.50 – 0.75 | High | Schedule maintenance |
| 0.75 – 1.00 | Critical | Immediate intervention |

---

## Evaluation Methodology

### In-sample (demo only)
Quick sanity check via `run_demo.py` — not used for performance claims.

### Rigorous (LOCO)
1. **Leave-One-Client-Out** — train on N−1 clients, test on held-out client
2. **Leakage controls** — TF-IDF, imputation, z-scores fit on train only
3. **Cost-sensitive threshold** — tuned on validation clients (FN=4h, FP=0.5h)
4. **Baselines** — rule-based, logistic regression, random forest
5. **Ablations** — quantify feature group contributions
6. **Calibration** — Brier score + expected calibration error

See [docs/evaluation.md](docs/evaluation.md) for the full protocol.

### Business metric (downtime reduction)

```
downtime_saved = (TP × 3.5h) − (FP × 0.5h)
reduction_pct  = downtime_saved / total_possible_downtime
```

**Performance:** mean / P95 / max inference latency per server (must stay < 5s)

---

## Testing

```bash
python3 -m pytest tests/ -v
python3 scripts/evaluate_rigorous.py --clients 4 --servers-per-dc 15
```

**17 tests** + GitHub Actions CI (Python 3.9/3.11 + LOCO smoke test).

| Test module | Validates |
|---|---|
| `test_pipeline.py` | Data, features, model, end-to-end |
| `test_rigorous_eval.py` | LOCO splits, leakage fix, baselines |

---

## For Senior / Principal Reviewers

This project is designed as a **supporting portfolio piece** demonstrating:

| Signal | Evidence in repo |
|---|---|
| Generalization thinking | LOCO evaluation across clients |
| Leakage awareness | Train-only fit for all transformers |
| Baseline discipline | Rule / LR / RF comparisons |
| Feature importance via ablation | Text logs −38% F1 when removed |
| Business alignment | Cost-sensitive threshold, downtime metric |
| Production awareness | Architecture doc, CI, latency benchmarks |
| Honest limitations | Synthetic data, no streaming, documented gaps |

**LinkedIn framing (recommended):**
> End-to-end predictive maintenance prototype with LOCO evaluation, baseline comparisons, and cost-sensitive alerting. Multi-modal pipeline (metrics + logs + maintenance) achieving 0.89 F1 across held-out clients on synthetic data.

---

| Requirement | Choice | Why |
|---|---|---|
| 40% downtime reduction | 6h prediction horizon | Time for preventive action |
| Cross-client generalization | Z-score + global model | No client overfitting |
| New infra adaptation | Incremental ensemble | Immediate base + local improvement |
| 25% missing logs | Impute + indicators + native NA | Robust triple strategy |
| <5s inference | LightGBM over deep learning | Speed + tabular performance |
| Text logs | TF-IDF over embeddings | Fast, no GPU, interpretable |

---

## Limitations & Future Work

**Current limitations:**
- Synthetic data has idealized failure patterns
- Batch CSV only (no streaming)
- No PagerDuty/Slack alerting integration

**Roadmap:**
- [ ] Real-time streaming (Kafka / Redis)
- [ ] REST API (FastAPI)
- [ ] Semantic log embeddings
- [ ] SHAP explainability
- [ ] Docker + CI/CD

---

## Contributing

1. Fork the repo
2. Create a branch: `git checkout -b feature/my-feature`
3. Make changes and run tests: `python3 -m pytest tests/ -v`
4. Commit: `git commit -m "Add my feature"`
5. Push and open a Pull Request

---

## License

This project is released under the [MIT License](LICENSE).

---

<p align="center">
  <strong>Enterprise Server Failure Prediction</strong><br>
  Predictive maintenance at scale · Built with Python, LightGBM & Streamlit
</p>
