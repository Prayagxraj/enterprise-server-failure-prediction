# Architecture & Production Considerations

## System overview

```
Monitoring sources → Feature pipeline → LightGBM (+ client adapter) → Risk scoring → Dashboard / alerts
```

## Inference at fleet scale

### Single-server latency budget

Measured: **~0.05s per server** (target: < 5s)

### Fleet batch scoring

| Fleet size | Serial time | 16 parallel workers |
|---|---|---|
| 5,000 servers | ~4.2 min | ~16s |
| 50,000 servers | ~42 min | ~2.6 min |

### Recommended production architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│ Metrics/logs│───▶│ Feature store│───▶│ Batch scorer    │
│ (Kafka/S3)  │    │ (Redis/cache)│    │ (K8s job/worker)│
└─────────────┘    └──────────────┘    └────────┬────────┘
                                                 │
                    ┌──────────────┐    ┌────────▼────────┐
                    │ Alert router │◀───│ Risk rankings   │
                    │ PagerDuty    │    │ + SHAP reasons  │
                    └──────────────┘    └─────────────────┘
```

## Design decisions (senior-level)

| Decision | Choice | Alternative considered | Rationale |
|---|---|---|---|
| Model | LightGBM | LSTM, Transformer | Sub-5s latency, handles missing values, strong tabular performance |
| Text logs | TF-IDF | Sentence embeddings | 100× faster inference, no GPU, interpretable |
| Generalization | LOCO validation | Random split | Matches multi-tenant deployment |
| Adaptation | Client ensemble | Retrain global | Fast onboarding for new clients |
| Threshold | Cost-optimized | Fixed 0.5 | Aligns with downtime economics |

## Data leakage prevention

All transformers are **fit on training clients only** and applied to validation/test:

- `DataPreprocessor` — median imputation
- `TextLogFeatureExtractor` — TF-IDF vocabulary
- `FeaturePipeline` — z-score statistics
- Threshold tuning — validation clients only

## Model lifecycle (recommended)

1. **Train** — weekly on rolling 30-day window
2. **Validate** — LOCO + baseline comparison
3. **Register** — MLflow model registry (future)
4. **Deploy** — batch scorer with pinned artifact version
5. **Monitor** — drift on feature distributions, calibration decay
6. **Retrain trigger** — LOCO F1 drops > 5% or failure rate shifts

## Failure modes

| Risk | Mitigation |
|---|---|
| New client with different hardware profile | Environment adapter + LOCO monitoring |
| Log format change | Template drift detection, fallback to metrics-only |
| Missing data spike | Missing indicators + imputation + alert on data quality |
| Over-alerting (FP) | Cost-sensitive threshold tuning |
| Missed failures (FN) | Recall-focused threshold variant for critical tiers |

## What this prototype includes vs production

| Capability | Prototype | Production target |
|---|---|---|
| LOCO evaluation | ✅ | ✅ |
| Baselines & ablations | ✅ | ✅ |
| Batch CSV inference | ✅ | Streaming |
| Streamlit dashboard | ✅ | Grafana + API |
| Model registry | ❌ | MLflow |
| Drift monitoring | ❌ | Evidently / custom |
| CI/CD | ✅ (tests + eval smoke) | Full pipeline |

## Security & compliance

- No PII in synthetic generator
- Real deployment requires log sanitization
- Model artifacts should be access-controlled
- Audit trail for predictions on production systems
