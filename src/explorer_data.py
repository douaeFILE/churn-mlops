
import pandas as pd

# Charger les données brutes
df = pd.read_csv("data/raw/clients.csv")

# Dimensions du dataset
print("Dimensions du dataset (lignes, colonnes) :", df.shape)
print("Nombre de lignes :", len(df))
print("Nombre de colonnes :", df.shape[1])

# Afficher les noms des colonnes
print("\nColonnes du dataset :")
print(df.columns.tolist())

# Afficher le type de chaque colonne
print("\nTypes des colonnes :")
print(df.dtypes)

# Afficher les premières lignes
print("\nAperçu des données :")
print(df.head())

# Identifier les doublons
print("\nIdentifiants clients en double :")
print(df["client_id"].duplicated().sum())

# Identifier les valeurs manquantes
print("\nValeurs manquantes par colonne :")
print(df.isna().sum())

# Identifier les consommations négatives
print("\nConsommations négatives :")
print((df["data_go_mois"] < 0).sum())

# Calculer le taux de churn
print("\nTaux de churn :")
print(f"{df['churn'].mean() * 100:.2f} %")


