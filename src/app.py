
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent

modele = None


@asynccontextmanager
async def lifespan(app):
    global modele
    modele = joblib.load(ROOT / "model/model.joblib")
    yield


app = FastAPI(
    title="Churn Telecom API",
    version="1.0",
    lifespan=lifespan
)


# Validation des donnees
class Client(BaseModel):
    anciennete_mois: int = Field(ge=0)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(ge=0)
    data_go_mois: float = Field(ge=0)
    nb_appels_service_client: int = Field(ge=0)


# Structure de la reponse
class Prediction(BaseModel):
    probabilite: float = Field(ge=0, le=1)
    classe: Literal[0, 1]
    version: str


# Verification de la disponibilite
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": modele is not None
    }


# Prediction du churn
@app.post("/predict", response_model=Prediction)
def predict(client: Client):

    X = pd.DataFrame([client.model_dump()])

    X = X[list(modele.feature_names_in_)]

    probabilite = float(modele.predict_proba(X)[0, 1])
    classe = int(modele.predict(X)[0])

    return {
        "probabilite": probabilite,
        "classe": classe,
        "version": "1.0"
    }

@app.post("/predict_batch")
def predict_batch(clients: list[Client]):
    return [predict(client) for client in clients]
