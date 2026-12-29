"""Local-only FastAPI dashboard. No remote model calls or persistence."""
from pathlib import Path
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from signalguard import analyze, parse_csv, sample_frame, sample_csv, MAX_BYTES

app = FastAPI(title="SignalGuard AI",version="1.0.0")
BASE = Path(__file__).parent

@app.get("/",response_class=HTMLResponse)
def home():
    return (BASE/"index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    return {"status":"ok","model":"Isolation Forest","scope":"local"}

@app.get("/api/sample.csv",response_class=PlainTextResponse)
def download_sample():
    return PlainTextResponse(sample_csv(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=signalguard-sample.csv"})

@app.get("/api/sample")
def sample(quantile:float=.98):
    try:
        result = analyze(sample_frame(),quantile)
        result["source"]="Synthetic telemetry benchmark (seed 19)"
        return result
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc

@app.post("/api/analyze")
async def upload(request:Request,quantile:float=.98):
    chunks=[]
    length=0
    async for chunk in request.stream():
        length+=len(chunk)
        if length>MAX_BYTES:
            raise HTTPException(413,"CSV must be smaller than 1 MB.")
        chunks.append(chunk)
    try:
        raw=b"".join(chunks).decode("utf-8-sig")
        output=analyze(parse_csv(raw),quantile)
        output["source"]="Uploaded telemetry (processed locally)"
        return output
    except (UnicodeDecodeError,ValueError) as exc:
        raise HTTPException(422,str(exc)) from exc
