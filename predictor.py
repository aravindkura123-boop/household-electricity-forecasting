"""Inference module: exported LSTM weights -> forecast. NumPy only, CPU only."""
import json
import os
from datetime import datetime, timedelta

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class Forecaster:
    def __init__(self, folder=os.path.join(ROOT, "artifacts")):
        self.cfg = json.load(open(os.path.join(folder, "config.json")))
        w = np.load(os.path.join(folder, "lstm_weights.npz"))
        self.wi, self.wh = w["lstm.weight_ih_l0"], w["lstm.weight_hh_l0"]
        self.b = w["lstm.bias_ih_l0"] + w["lstm.bias_hh_l0"]
        self.head_w, self.head_b = w["head.weight"], w["head.bias"]

    def predict(self, kw, start):
        """kw: hourly mean kW for `window` consecutive hours, the first one at `start`."""
        c = self.cfg
        kw = np.asarray(kw, np.float64)
        t = [start + timedelta(hours=i) for i in range(len(kw))]
        hour = np.array([d.hour for d in t]) * 2 * np.pi / 24
        day = np.array([d.weekday() for d in t]) * 2 * np.pi / 7
        x = np.stack([(kw - c["mean"]) / c["std"], np.sin(hour), np.cos(hour),
                      np.sin(day), np.cos(day)], 1)
        n = self.wh.shape[1]
        h = cell = np.zeros(n)
        for row in x:
            i, f, g, o = np.split(self.wi @ row + self.wh @ h + self.b, 4)
            cell = _sigmoid(f) * cell + _sigmoid(i) * np.tanh(g)
            h = _sigmoid(o) * np.tanh(cell)
        raw = (self.head_w @ h + self.head_b) * c["std"] + c["mean"]
        return np.clip(raw, 0, None)

    def forecast(self, kw, start):
        p = self.predict(kw, start)
        end = start + timedelta(hours=len(kw) - 1)
        out = []
        for h, y, lo, hi in zip(self.cfg["horizons"], p, self.cfg["interval_q10"], self.cfg["interval_q90"]):
            out.append(dict(horizon=h, time=(end + timedelta(hours=h)).isoformat(sep=" ", timespec="minutes"),
                            kw=round(float(y), 3), low=round(max(0.0, float(y + lo)), 3),
                            high=round(float(y + hi), 3)))
        return out
