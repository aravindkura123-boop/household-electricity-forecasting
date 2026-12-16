"""Flask app: browser -> /api/forecast -> predictor.Forecaster -> LSTM weights."""
import csv
import io
import json
import math
import os
from datetime import datetime, timedelta

from flask import Flask, jsonify, render_template, request

from predictor import ROOT, Forecaster

STATEMENT = ("A coursework demonstration trained on one French household (2006-2010). The range is an 80% "
             "interval from validation errors. Do not use it for billing, safety or grid decisions.")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
model = Forecaster()
W = model.cfg["window"]


def _json(name):
    p = os.path.join(ROOT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def bad(msg, code=400):
    return jsonify(error=msg), code


def parse_csv(text):
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if not rows:
        raise ValueError("The file is empty. Upload a CSV with columns datetime,kw.")
    if [c.strip().lower() for c in rows[0]] != ["datetime", "kw"]:
        raise ValueError("The first line must be exactly: datetime,kw")
    rows = rows[1:]
    if len(rows) < W:
        raise ValueError(f"Need at least {W} hourly rows (one week); this file has {len(rows)}.")
    rows = rows[-W:]
    try:
        times = [datetime.fromisoformat(r[0].strip()) for r in rows]
        kw = [float(r[1]) for r in rows]
    except (ValueError, IndexError):
        raise ValueError("Every row needs a date like 2010-03-01 14:00 and a number for kw.") from None
    if any(b - a != timedelta(hours=1) for a, b in zip(times, times[1:])):
        raise ValueError("Rows must be consecutive hours, oldest first, with no gaps.")
    if any(not math.isfinite(v) or v < 0 or v > 100 for v in kw):
        raise ValueError("kw values must be between 0 and 100.")
    return kw, times[0]


@app.get("/")
def index():
    return render_template("index.html", m=_json("metrics.json"))


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/api/samples")
def samples():
    return jsonify([dict(start=p["start"], kw=p["kw"]) for p in _json("artifacts/parity.json")])


@app.post("/api/forecast")
def forecast():
    try:
        if "file" in request.files:
            f = request.files["file"]
            if not f.filename.lower().endswith(".csv"):
                return bad("That is not a CSV file. Choose a .csv with columns datetime,kw.")
            kw, start = parse_csv(f.read().decode("utf-8-sig"))
        else:
            i = int((request.get_json(silent=True) or {})["sample"])
            if i < 0:
                raise IndexError
            p = _json("artifacts/parity.json")[i]
            kw, start = p["x_kw"], datetime.fromisoformat(p["start"])
    except UnicodeDecodeError:
        return bad("That file is not text. Choose a .csv with columns datetime,kw.")
    except (KeyError, IndexError, TypeError):
        return bad("Choose a CSV file or one of the sample weeks.")
    except ValueError as e:
        return bad(str(e))
    return jsonify(history=[round(v, 3) for v in kw], start=start.isoformat(sep=" ", timespec="minutes"),
                   forecast=model.forecast(kw, start), statement=STATEMENT)


@app.errorhandler(413)
def too_big(_):
    return bad("That file is larger than 2 MB. One week of hourly data is only a few KB.", 413)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
