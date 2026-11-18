
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.pipeline import nettoyer
from src.schema import schema_clients


@pytest.fixture
def donnees_brutes():
    return pd.read_csv("data/raw/clients.csv")


def test_donnees_brutes_invalides(donnees_brutes):
    with pytest.raises(SchemaErrors):
        schema_clients.validate(donnees_brutes, lazy=True)


def test_donnees_nettoyees_valides(donnees_brutes):
    df_propre = nettoyer(donnees_brutes)
    schema_clients.validate(df_propre, lazy=True)


def test_taux_churn(donnees_brutes):
    df_propre = nettoyer(donnees_brutes)
    taux = df_propre["churn"].mean()

    assert 0.10 <= taux <= 0.60
