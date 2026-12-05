
from datetime import datetime, timezone
from pathlib import Path
import sys

from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJET))

from src.train import entrainer
from src.promote import promouvoir_meilleur, exporter_champion


@dag(
    dag_id="mlops_entrainement",
    schedule=None,
    start_date=datetime(2026, 11, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "mlflow"],
)
def pipeline_entrainement():

    @task
    def verifier_donnees():
        chemin = PROJET / "data/processed/clients_clean.csv"

        if not chemin.exists():
            raise FileNotFoundError(chemin)

        return str(chemin)

    @task
    def entrainer_modele(data, config):
        return entrainer(
            data=data,
            model=config["model"],
            C=config.get("C", 1.0),
            n_estimators=config.get("n_estimators", 200),
            max_depth=config.get("max_depth"),
        )

    @task
    def promouvoir(aucs):
        if len(aucs) != 4:
            raise ValueError("Les 4 entraînements doivent réussir.")

        return promouvoir_meilleur()

    @task
    def exporter(version):
        exporter_champion()
        return version

    configurations = [
        {"model": "logistic", "C": 0.1},
        {"model": "logistic", "C": 1.0},
        {"model": "random_forest", "n_estimators": 200, "max_depth": 6},
        {"model": "random_forest", "n_estimators": 300, "max_depth": None},
    ]

    data = verifier_donnees()

    aucs = entrainer_modele.partial(
        data=data
    ).expand(config=configurations)

    version = promouvoir(aucs)
    exporter(version)


pipeline_entrainement()
