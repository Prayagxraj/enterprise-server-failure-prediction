# Evaluation Protocol

This document describes the **senior-level evaluation methodology** used to assess model quality beyond in-sample metrics.

## Why rigorous evaluation?

Training-set F1 = 1.0 on synthetic data is **not credible** for portfolio or production claims. We use held-out evaluation that mirrors real deployment:

- New clients appear that the model has never seen
- Thresholds must be tuned without peeking at test data
- Business cost of false alarms matters

## Protocol

### 1. Leave-One-Client-Out (LOCO)

For each client `C`:

1. **Train** on all other clients
2. **Tune threshold** on a validation subset of training clients (cost-sensitive)
3. **Evaluate** on held-out client `C`

Report per-client and mean ± std metrics.

### 2. Leakage controls

| Component | Control |
|---|---|
| TF-IDF vectorizer | Fit on train only |
| Median imputation | Computed on train only |
| Z-score normalization | Stats fit on train only |
| Maintenance reference time | Fixed at train label timestamp |

### 3. Baselines

| Model | Purpose |
|---|---|
| Rule-based | Memory > 85%, high stress, error count |
| Logistic Regression | Linear baseline |
| Random Forest | Non-linear tree ensemble |
| LightGBM (ours) | Production candidate |

### 4. Ablation study

| Variant | Removed |
|---|---|
| `full_model` | — |
| `no_text_logs` | Error + crash TF-IDF |
| `no_maintenance` | Maintenance features |
| `metrics_only` | Text + maintenance |

### 5. Cost-sensitive threshold

Minimize expected operational cost on validation set:

```
cost = FN × 4.0h + FP × 0.5h
```

Default 0.5 threshold is **not** used for LOCO reporting.

### 6. Calibration

- **Brier score** — probability accuracy
- **ECE** — expected calibration error across bins

## Running evaluation

```bash
python3 scripts/evaluate_rigorous.py --clients 6 --servers-per-dc 40
python3 scripts/evaluate_rigorous.py --output reports/loco_eval.json
```

## Interpreting results

| Metric | Good signal |
|---|---|
| LOCO F1 mean | > 0.70 on synthetic v1 |
| LOCO F1 std | Low variance across clients |
| vs rule baseline | LightGBM should win clearly |
| Ablation delta | Text logs should matter most |
| Brier score | Lower is better (< 0.15) |
| Downtime reduction | ≥ 40% on held-out clients |

## Limitations

- Data is synthetic — real-world LOCO scores will differ
- No temporal drift simulation yet
- Single prediction horizon (6 hours)

See [architecture.md](architecture.md) for production deployment considerations.
