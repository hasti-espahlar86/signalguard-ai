"""Causal Isolation Forest detector with chronologically separated calibration."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support

WINDOW = 24
MIN_ROWS = 120
MAX_ROWS = 5000
MAX_BYTES = 1_000_000
FEATURE_NAMES = ("level", "robust residual", "step change", "trend departure", "local volatility")


def sample_frame(seed: int = 19, n: int = 480) -> pd.DataFrame:
    """Reproducible, entirely synthetic CPU-like signal. No external data."""
    if n != 480:
        raise ValueError("The published benchmark has exactly 480 observations.")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    noise = rng.normal(0, 0.72, n)
    values = 42 + 4.7*np.sin(t*2*np.pi/48) + 1.4*np.sin(t*2*np.pi/12) + 0.004*t + noise
    labels = np.zeros(n, dtype=int)
    # All incidents are strictly after the chronological train/calibration cutoff (216).
    for start, stop, delta in [(248,251,20), (288,293,-19), (330,331,25), (367,374,22), (422,426,-25), (454,456,24)]:
        values[start:stop] += delta + rng.normal(0, 0.4, stop-start)
        labels[start:stop] = 1
    start = datetime(2026,1,1,tzinfo=timezone.utc)
    return pd.DataFrame({"timestamp":[start+timedelta(minutes=30*int(i)) for i in t],"value":values.round(4),"label":labels})


def parse_csv(raw: str) -> pd.DataFrame:
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_BYTES:
        raise ValueError("CSV must be UTF-8 and at most 1 MB.")
    try:
        reader = csv.reader(io.StringIO(raw.lstrip('\ufeff')), strict=True)
        header = next(reader)
        cols = [h.strip().lower() for h in header]
        if set(cols) not in ({"timestamp", "value"}, {"timestamp", "value", "label"}) or len(cols)!=len(set(cols)):
            raise ValueError("Columns must be timestamp,value and optionally label (0 or 1).")
        records = []
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != len(cols):
                raise ValueError(f"Row {reader.line_num} has the wrong number of columns.")
            if len(records) >= MAX_ROWS:
                raise ValueError(f"Maximum {MAX_ROWS:,} observations per upload.")
            records.append(dict(zip(cols, row)))
    except (csv.Error, StopIteration) as exc:
        raise ValueError("Invalid or empty CSV.") from exc
    if len(records) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} observations are needed for training and held-out monitoring.")
    df = pd.DataFrame(records)
    try:
        # Explicit UTC normalization; naive timestamps are interpreted as UTC.
        ts = pd.to_datetime(df.timestamp, utc=True, format="ISO8601", errors="raise")
        values = pd.to_numeric(df.value, errors="raise").to_numpy(dtype=float)
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError("Use ISO-8601 timestamps (e.g. 2026-01-01T12:30:00Z) and numeric values.") from exc
    if ts.isna().any() or not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12:
        raise ValueError("Missing/non-finite values or magnitudes above 10^12 are not supported.")
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ValueError("Timestamps must be unique and strictly ascending; rows are never silently reordered.")
    result = pd.DataFrame({"timestamp":ts,"value":values})
    if "label" in df:
        labels = df.label.astype(str).str.strip()
        if not labels.isin(["0","1"]).all():
            raise ValueError("Label, if supplied, must be 0 (normal) or 1 (anomaly).")
        result["label"] = labels.astype(int)
    return result


def causal_features(values: np.ndarray, train_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's context uses ONLY preceding observations; scale fitted on train."""
    values = np.asarray(values, dtype=float)
    training = values[:train_end]
    center = np.median(training)
    global_scale = max(float(np.median(np.abs(training-center))*1.4826), float(np.std(training))*0.1, 1e-8)
    features = np.full((len(values),5), np.nan)
    past_center = np.full(len(values),np.nan)
    past_scale = np.full(len(values),np.nan)
    for i in range(WINDOW,len(values)):
        past = values[i-WINDOW:i]
        median = np.median(past)
        local_scale = max(float(np.median(np.abs(past-median))*1.4826),global_scale*0.2,1e-8)
        recent = past[-6:]
        local_trend = np.median(recent)
        features[i] = [(values[i]-center)/global_scale, (values[i]-median)/local_scale,
                      (values[i]-past[-1])/global_scale, (values[i]-local_trend)/local_scale,
                      np.std(recent)/global_scale]
        past_center[i], past_scale[i] = median, local_scale
    return features,past_center,past_scale


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    labels, predictions = labels.astype(int),predictions.astype(int)
    tp,fp,fn,tn = (int(np.sum((labels==a)&(predictions==b))) for a,b in [(1,1),(0,1),(1,0),(0,0)])
    p,r,f,_ = precision_recall_fscore_support(labels,predictions,average="binary",zero_division=0)
    return {"precision":round(float(p),4),"recall":round(float(r),4),"f1":round(float(f),4),"tp":tp,"fp":fp,"fn":fn,"tn":tn,"positives":int(labels.sum())}


def analyze(df: pd.DataFrame, quantile: float = .98) -> dict:
    if not .90 <= quantile <= .995 or not np.isfinite(quantile):
        raise ValueError("Alert quantile must be between 0.90 and 0.995.")
    n = len(df)
    if not MIN_ROWS <= n <= MAX_ROWS:
        raise ValueError(f"Expected {MIN_ROWS}–{MAX_ROWS} rows.")
    train_end = int(n*.30)
    cal_end = int(n*.45)
    if train_end <= WINDOW+10 or cal_end-train_end<10:
        raise ValueError("Insufficient history for model initialization.")
    values = df.value.to_numpy(dtype=float)
    feat,center,scale = causal_features(values, train_end)
    forest = IsolationForest(n_estimators=160,max_samples=min(256,train_end-WINDOW),random_state=42,n_jobs=1,contamination="auto")
    forest.fit(feat[WINDOW:train_end])
    scores = np.full(n,np.nan)
    scores[WINDOW:] = -forest.score_samples(feat[WINDOW:])
    baseline = np.abs(feat[:,1])
    threshold = float(np.quantile(scores[train_end:cal_end],quantile))
    baseline_threshold = float(np.quantile(baseline[train_end:cal_end],quantile))
    # Quantile determines the alert boundary without using evaluation labels or distribution.
    alerts = (scores>threshold) & (np.arange(n)>=cal_end)
    base_alerts = (baseline>baseline_threshold) & (np.arange(n)>=cal_end)
    timestamps = pd.to_datetime(df.timestamp,utc=True)
    intervals = np.diff(timestamps.astype('int64').to_numpy())
    warnings = []
    if len(intervals) and not np.all(intervals==np.median(intervals)):
        warnings.append("Irregular observation spacing: features are row-based, not elapsed-time based.")
    if "label" in df and df.label.iloc[:cal_end].sum():
        warnings.append("Ground-truth labels indicate incidents in the initialization period. The fitted model or calibration may be contaminated; labels are never used to fit.")
    rows = []
    for i in range(n):
        finite = i>=WINDOW
        row = {"index":i,"timestamp":timestamps.iloc[i].isoformat().replace('+00:00','Z'),"value":round(float(values[i]),6),
               "phase":"train" if i<train_end else "calibration" if i<cal_end else "monitor",
               "score":round(float(scores[i]),5) if finite else None,"baseline":round(float(baseline[i]),5) if finite else None,
               "alert":bool(alerts[i]),"baseline_alert":bool(base_alerts[i]),"median":round(float(center[i]),6) if finite else None,
               "deviation":round(float(feat[i,1]),5) if finite else None}
        if finite and alerts[i]:
            components = [(abs(feat[i,1]),"Abrupt departure from recent median"),(abs(feat[i,2]),"Large jump from previous observation"),(abs(feat[i,3]),"Departure from recent trend"),(abs(feat[i,0]),"Unusual level relative to training history")]
            row["reason"]=max(components,key=lambda x:x[0])[1]
        else:
            row["reason"]=None
        if "label" in df: row["label"]=int(df.label.iloc[i])
        rows.append(row)
    metrics = None
    if "label" in df:
        labels=df.label.to_numpy()[cal_end:]
        metrics={"model":_metrics(labels,alerts[cal_end:]),"baseline":_metrics(labels,base_alerts[cal_end:])}
    return {"rows":rows,"threshold":round(threshold,5),"baseline_threshold":round(baseline_threshold,5),"quantile":quantile,
            "train_end":train_end,"cal_end":cal_end,"total":n,"monitor_count":n-cal_end,"alert_count":int(alerts.sum()),
            "baseline_alert_count":int(base_alerts.sum()),"metrics":metrics,"warnings":warnings,"window":WINDOW,
            "model":"Isolation Forest","timestamp_min":rows[0]["timestamp"],"timestamp_max":rows[-1]["timestamp"]}


def sample_csv() -> str:
    return sample_frame().to_csv(index=False,date_format="%Y-%m-%dT%H:%M:%SZ")
