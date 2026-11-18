
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sys

import pandas as pd
from airflow.sdk import dag, task

# Chemin du projet
PROJET = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJET))

from src.pipeline import nettoyer
from src.schema import schema_clients


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 11, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["dataops", "qualite"],
)
def pipeline_dataops():

    @task
    def extraire() -> str:
        chemin = PROJET / "data/raw/clients.csv"

        if not chemin.exists():
            raise FileNotFoundError(chemin)

        print(f"Fichier brut : {chemin}")
        return str(chemin)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        df = pd.read_csv(chemin_brut)
        df_propre = nettoyer(df)

        chemin = PROJET / "data/interim/clients_clean.csv"
        chemin.parent.mkdir(parents=True, exist_ok=True)

        df_propre.to_csv(chemin, index=False)
        print(f"Données nettoyées : {len(df_propre)} lignes")

        return str(chemin)

    @task
    def valider_donnees(chemin: str) -> str:
        df = pd.read_csv(chemin)

        schema_clients.validate(df, lazy=True)
        print("Validation Pandera réussie.")

        return chemin

    @task
    def publier(chemin_valide: str) -> str:
        destination = PROJET / "data/processed/clients_clean.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copyfile(chemin_valide, destination)

        print(f"Dataset publié : {destination}")
        return str(destination)

    fichier_brut = extraire()
    fichier_propre = nettoyer_donnees(fichier_brut)
    fichier_valide = valider_donnees(fichier_propre)
    publier(fichier_valide)


pipeline_dataops()
