import json
import sqlite3
from contextlib import closing
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

API_KEY = "test-api-key"
HEADERS = {"X-API-Key": API_KEY}

PAYLOAD = {
    "Administrative": 2,
    "Administrative_Duration": 30.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 20,
    "ProductRelated_Duration": 500.0,
    "BounceRates": 0.02,
    "ExitRates": 0.03,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class FakeModel:
    def predict(self, X):
        return [1]

    def predict_proba(self, X):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def client_factory(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", API_KEY)
    api = import_module("asi_project.api.app")

    package = SimpleNamespace(
        model=FakeModel(),
        metadata={
            "model_name": "test_model",
            "git_sha": "abcdef123456",
        },
    )

    monkeypatch.setattr(api, "load_model_package", lambda _: package)
    monkeypatch.setattr(api, "model", {})

    def make_client(persistence="disabled"):
        settings = api.Settings(
            _env_file=None,
            api_key=API_KEY,
            persistence=persistence,
            database_url=f"sqlite:///{tmp_path / 'predictions.db'}",
        )
        monkeypatch.setattr(api, "settings", settings)
        return TestClient(api.app)

    return make_client


def test_healthz(client_factory):
    with client_factory() as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "test_model@abcdef1",
        "persistence": "disabled",
    }


def test_valid_prediction(client_factory):
    with client_factory() as client:
        response = client.post("/predict", json=PAYLOAD, headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {
        "label": 1,
        "probability": 0.8,
        "model_version": "test_model@abcdef1",
    }


def test_invalid_prediction(client_factory):
    with client_factory() as client:
        response = client.post("/predict", json={}, headers=HEADERS)

    assert response.status_code == 422


def test_missing_api_key(client_factory):
    with client_factory() as client:
        response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 401


def test_wrong_api_key(client_factory):
    with client_factory() as client:
        response = client.post(
            "/predict",
            json=PAYLOAD,
            headers={"X-API-Key": "wrong-key"},
        )

    assert response.status_code == 401


def test_sql_persistence(client_factory, tmp_path):
    with client_factory("sql") as client:
        response = client.post("/predict", json=PAYLOAD, headers=HEADERS)

    assert response.status_code == 200

    with closing(sqlite3.connect(tmp_path / "predictions.db")) as connection:
        rows = connection.execute(
            """
            SELECT created_at, payload, label, probability, model_version
            FROM predictions
            """
        ).fetchall()

    assert len(rows) == 1

    created_at, payload, label, probability, model_version = rows[0]

    assert created_at
    assert json.loads(payload) == PAYLOAD
    assert label == 1
    assert probability == 0.8
    assert model_version == "test_model@abcdef1"


def test_disabled_persistence(client_factory, tmp_path):
    with client_factory("disabled") as client:
        response = client.post("/predict", json=PAYLOAD, headers=HEADERS)

    assert response.status_code == 200
    assert not (tmp_path / "predictions.db").exists()
