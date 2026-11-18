
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.schema import schema_clients


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    # Travailler sur une copie
    resultat = df.copy()

    # Supprimer les doublons
    resultat = resultat.drop_duplicates(
        subset=["client_id"]
    ).copy()

    # Corriger les valeurs négatives et manquantes
    for colonne in ["charges_mensuelles", "data_go_mois"]:
        resultat.loc[resultat[colonne] < 0, colonne] = np.nan
        resultat[colonne] = resultat[colonne].fillna(
            resultat[colonne].median()
        )

    return resultat.reset_index(drop=True)


def preparer(fichier_entree, fichier_sortie):
    df = pd.read_csv(fichier_entree)
    df_propre = nettoyer(df)

    # Vérifier le contrat avant publication
    schema_clients.validate(df_propre, lazy=True)

    sortie = Path(fichier_sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df_propre.to_csv(sortie, index=False)

    print(f"{len(df_propre)} lignes publiées dans {sortie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="data/raw/clients.csv"
    )
    parser.add_argument(
        "--output", default="data/processed/clients_clean.csv"
    )
    args = parser.parse_args()

    preparer(args.input, args.output)
