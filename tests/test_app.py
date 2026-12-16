import io
import json
import os
import sys
from datetime import datetime

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app import app, model  # noqa: E402


@pytest.fixture
def client():
    return app.test_client()


def upload(client, data, name="x.csv"):
    return client.post("/api/forecast", data={"file": (io.BytesIO(data), name)})


def test_health_and_index(client):
    assert client.get("/health").get_json() == {"status": "ok"}
    assert b"Aravind Kura" in client.get("/").data


@pytest.mark.parametrize("i", [0, 1, 2])
def test_parity_with_notebook(i):
    p = json.load(open(os.path.join(ROOT, "artifacts", "parity.json")))[i]
    got = model.predict(p["x_kw"], datetime.fromisoformat(p["start"]))
    np.testing.assert_allclose(got, p["notebook"], atol=1e-3)


def test_sample(client):
    r = client.post("/api/forecast", json={"sample": 0})
    assert r.status_code == 200 and [f["horizon"] for f in r.get_json()["forecast"]] == [1, 6, 24]


@pytest.mark.parametrize("name", sorted(os.listdir(os.path.join(ROOT, "tests", "unseen"))))
def test_unseen(client, name):
    with open(os.path.join(ROOT, "tests", "unseen", name), "rb") as f:
        assert upload(client, f.read(), name).status_code == 200


@pytest.mark.parametrize("data,name", [(b"", "a.csv"), (b"hello", "a.txt"), (b"a,b\n1,2", "a.csv"),
                                       (b"datetime,kw\n2024-01-01 00:00,1", "a.csv"), (b"\xff\xfe\x81", "a.csv")])
def test_invalid(client, data, name):
    r = upload(client, data, name)
    assert r.status_code == 400 and r.get_json()["error"]


def test_no_input(client):
    assert client.post("/api/forecast").status_code == 400
