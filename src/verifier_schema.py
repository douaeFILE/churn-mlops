
import pandas as pd
from pandera.errors import SchemaErrors
from src.schema import schema_clients

df = pd.read_csv("data/raw/clients.csv")

try:
    schema_clients.validate(df, lazy=True)
    print("Données conformes au contrat.")
except SchemaErrors as erreur:
    print("Contrat de données non respecté.")
    print("\nRègles violées :")
    print(
        erreur.failure_cases[
            ["column", "check", "failure_case"]
        ].drop_duplicates().to_string(index=False)
    )
