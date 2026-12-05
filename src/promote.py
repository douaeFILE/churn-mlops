
import argparse
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from mlflow import MlflowClient


mlflow.set_tracking_uri("sqlite:///mlflow.db")


def promouvoir_meilleur():
    client = MlflowClient()
    versions = client.search_model_versions("name='churn-model'")

    meilleur_auc = -1
    meilleure_version = None

    for version in versions:
        run = client.get_run(version.run_id)
        auc = run.data.metrics.get("auc", -1)

        if auc > meilleur_auc:
            meilleur_auc = auc
            meilleure_version = version.version

    if meilleure_version is None:
        raise ValueError("Aucun modèle disponible dans le registre.")

    client.set_registered_model_alias(
        "churn-model", "champion", meilleure_version
    )

    print(f"Champion : version {meilleure_version}, AUC={meilleur_auc:.4f}")
    return meilleure_version


def exporter_champion():
    modele = mlflow.sklearn.load_model("models:/churn-model@champion")

    destination = Path("model/model.joblib")
    destination.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(modele, destination)
    print(f"Champion exporté : {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["promouvoir", "exporter"]
    )
    args = parser.parse_args()

    if args.action == "promouvoir":
        promouvoir_meilleur()
    else:
        exporter_champion()
