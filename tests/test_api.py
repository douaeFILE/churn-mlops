import pytest
from fastapi.testclient import TestClient
from src.app import app

DONNEES = {
    "anciennete_mois": 2,
    "contrat": "Mensuel",
    "forfait": "Postpaye",
    "region": "Nord",
    "charges_mensuelles": 150,
    "data_go_mois": 10,
    "nb_appels_service_client": 5
}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_predict(client):
    r = client.post("/predict", json=DONNEES)
    assert r.status_code == 200, r.text
    assert 0 <= r.json()["probabilite"] <= 1


def test_client_risque(client):
    r = client.post("/predict", json=DONNEES)
    assert r.status_code == 200, r.text
    assert r.json()["classe"] == 1, r.json()


def test_contrat_invalide(client):
    donnees = DONNEES.copy()
    donnees["contrat"] = "Hebdo"
    r = client.post("/predict", json=donnees)
    assert r.status_code == 422
    assert any(
        e["loc"] == ["body", "contrat"]
        for e in r.json()["detail"]
    )
