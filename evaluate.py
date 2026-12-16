"""Final test-set evaluation (Milestone 4). Downloads the UCI data; needs pandas. Writes metrics.json."""
import io, json, urllib.request, zipfile
import numpy as np, pandas as pd
from predictor import Forecaster

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())) as z:
    raw = pd.read_csv(z.open("household_power_consumption.txt"), sep=";", na_values="?", low_memory=False)
raw.index = pd.to_datetime(raw.pop("Date") + " " + raw.pop("Time"), format="%d/%m/%Y %H:%M:%S")
s = raw["Global_active_power"].resample("1h").mean()
v = s.to_numpy().copy()
for i in np.where(np.isnan(v))[0]:
    v[i] = v[i - 168] if i >= 168 and not np.isnan(v[i - 168]) else v[i - 1]
s = pd.Series(v, index=s.index).bfill(limit=1).iloc[1:-1]
idx, y = s.index, s.to_numpy(np.float32)
f = Forecaster(); c = f.cfg; L, H = c["window"], np.array(c["horizons"])
assert len(y) == c["split"]["n"]
E_ = np.arange(c["split"]["val_end"], len(y) - H.max() + 1)

# batched version of Forecaster.predict
t = idx
feat = np.stack([(y - c["mean"]) / c["std"], np.sin(t.hour * 2 * np.pi / 24), np.cos(t.hour * 2 * np.pi / 24),
                 np.sin(t.dayofweek * 2 * np.pi / 7), np.cos(t.dayofweek * 2 * np.pi / 7)], 1)
X = np.stack([feat[e - L:e] for e in E_])
sig = lambda z: 1 / (1 + np.exp(-z))
h = cell = np.zeros((len(X), f.wh.shape[1]))
for k in range(L):
    a, b_, g, o = np.split(X[:, k] @ f.wi.T + h @ f.wh.T + f.b, 4, 1)
    cell = sig(b_) * cell + sig(a) * np.tanh(g)
    h = sig(o) * np.tanh(cell)
P = np.clip((h @ f.head_w.T + f.head_b) * c["std"] + c["mean"], 0, None)
assert np.allclose(P[0], f.predict(y[E_[0] - L:E_[0]], idx[E_[0] - L].to_pydatetime()), atol=1e-4)

T = E_[:, None] + H[None] - 1
Y = y[T]
preds = {"LSTM": P, "Persistence": np.repeat(y[E_ - 1][:, None], 3, 1), "Same hour yesterday": y[T - 24], "Same hour last week": y[T - 168]}
rows = [dict(model=k, mae=np.abs(p - Y).mean(0).tolist(), rmse=np.sqrt(((p - Y) ** 2).mean(0)).tolist()) for k, p in preds.items()]
lo, hi = P + c["interval_q10"], P + c["interval_q90"]
out = dict(rows=rows, test_windows=len(E_), test_from=str(idx[E_[0]].date()), test_to=str(idx[-1].date()),
           coverage=((Y >= np.maximum(lo, 0)) & (Y <= hi)).mean(0).tolist())
json.dump(out, open("metrics.json", "w"), indent=1)
print(json.dumps(out, indent=1))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
os.makedirs("report/figs", exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 2.8)); w = slice(2000, 2168)
ax.plot(idx[T[w, 1]], Y[w, 1], label="actual", lw=1); ax.plot(idx[T[w, 1]], P[w, 1], label="LSTM, +6 h", lw=1)
ax.fill_between(idx[T[w, 1]], np.maximum(lo[w, 1], 0), hi[w, 1], alpha=.2, label="80% interval")
ax.set_ylabel("kW"); ax.legend(fontsize=7); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig("report/figs/test_week.png", dpi=180)
fig, ax = plt.subplots(figsize=(7, 2.8)); xs = np.arange(3)
for j, r in enumerate(rows): ax.bar(xs + (j - 1.5) * .2, r["mae"], .2, label=r["model"])
ax.set_xticks(xs, ["+1 h", "+6 h", "+24 h"]); ax.set_ylabel("Test MAE (kW)"); ax.legend(fontsize=7, ncol=2); ax.set_ylim(0, max(max(r["mae"]) for r in rows) * 1.35)
fig.tight_layout(); fig.savefig("report/figs/mae.png", dpi=180)
