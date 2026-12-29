# SignalGuard AI

**Anomaly intelligence for operational time-series data.** A self-contained, CPU-only portfolio prototype that detects unusual observations using an actual trained Isolation Forest and a robust statistical baseline. No paid API, credentials, or external dataset are required.

## Why it exists

When server load, sensor readings, traffic, or operational metrics drift, people need to find unusual points and investigate the evidence—not trust an unexplained confidence score. SignalGuard exposes the model boundary, timeline, prior-window context and honest evaluation tradeoffs. It is an exploratory monitoring companion, not a production safety alarm.

## Try it locally

Python 3.12 recommended. Install and start:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. It loads a synthetic telemetry benchmark automatically. Upload a UTF-8 CSV using `timestamp,value,label` (label is optional), switch between Isolation Forest and robust residual views, choose a calibration quantile, inspect alerts, and export the scored series. All analysis is on the local server. Default server binding is loopback-only; do not expose it directly on the internet.

CSV needs at least 120 and at most 5,000 strictly increasing ISO-8601 timestamps (naive timestamps interpreted as UTC), finite numeric values and an optional label containing 0/1. Maximum request size 1 MB. Download a valid example from the dashboard. No file persistence, remote API, or trained artifact is required.

## Architecture

```text
CSV / deterministic synthetic sample
        │ schema validation (size, timestamps, values)
        ▼
chronological split: 30% fit → 15% calibrate → 55% monitor
        │ past-only 24-row robust features; training-only scaling
        ├───────────── Isolation Forest (160 trees, fixed seed)
        └───────────── Absolute robust residual baseline
        │ separately calibrate thresholds on historical calibration scores
        ▼
alert scores + evidence + optional label-based evaluation
        ▼
FastAPI → responsive HTML/SVG dashboard → CSV export
```

All features at index *i* use only the current measurement and rows before *i* (rolling median/MAD, step change, trend departure, local volatility); the normalization scale is fitted on training history. Model training ignores labels, as does threshold selection. Labels are only used to measure performance during the monitoring period. Both detectors use separate thresholds chosen from their own calibration score distribution; the default alert quantile is 98%. Increasing the quantile reduces sensitivity. Explanation hints identify conspicuous observed features, not SHAP values, causes, or formal model attribution.

## Benchmark — reproducible and honest

The included deterministic generator (seed 19) simulates 480 half-hourly telemetry points. Six injected incident bursts yield 22 labeled anomalous observations, all after the initialization cutoff. The dataset is **synthetic**, not real telemetry or a claim of production performance. Train/calibration/monitoring sizes: 144 / 72 / 264. At the fixed 98th percentile calibration boundary:

| Detector | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 47.7% | 95.5% | 63.6% | 21 | 23 | 1 | 219 |
| Robust residual | 88.2% | 68.2% | 76.9% | 15 | 2 | 7 | 240 |

The forest finds more labeled anomalies but generates more false alerts; the simpler baseline has better pointwise F1 on this sample. Choose based on human review capacity and missed-incident cost. Thresholds should be chosen using calibration or operational constraints, never by maximizing the held-out test scores. Real signals require independent validation and temporal backtesting. Anomalous initialization history, drift, irregular timestamps, and synthetic-label bias are known limitations. Detection does not identify root causes; inspect each alert.

## Reproduce the tests

```bash
python -m pip install httpx
python -m unittest -v
```

Tests cover reproducibility, unlabeled data, leakage boundaries, constant series, timestamp/data validation, and API entry points. The FastAPI OpenAPI schema is available at `/docs` while running. Browser visuals are rendered using built-in SVG; no CDN scripts are used.

## Project files

- `signalguard.py`: data validation, deterministic benchmark, causal features, model and evaluation
- `app.py`: local HTTP API and dashboard entry point
- `index.html`: responsive dashboard including chart, alert comparison and export
- `test_signalguard.py`: regression and API tests
- `requirements.txt`: tested dependency versions

## References

- [Scikit-learn — Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [Scikit-learn — evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [FastAPI documentation](https://fastapi.tiangolo.com/)

Development: AI-assisted portfolio project. The code and synthetic generator are original to this project; no third-party private datasets are included. Before claiming practical results, rerun the tests and compare performance on representative independent data.
