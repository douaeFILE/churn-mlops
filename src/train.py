
import argparse
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from mlflow.models import infer_signature


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-telecom")


def entrainer(
    data="data/processed/clients_clean.csv",
    model="logistic",
    C=1.0,
    n_estimators=200,
    max_depth=6,
):
    df = pd.read_csv(data)

    X = df.drop(columns=["churn", "client_id"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeriques = X.select_dtypes(include="number").columns.tolist()
    categories = X.select_dtypes(exclude="number").columns.tolist()

    preparation = ColumnTransformer([
        ("num", StandardScaler(), numeriques),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categories),
    ])

    if model == "logistic":
        classifieur = LogisticRegression(C=C, max_iter=1000)
    elif model == "random_forest":
        classifieur = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError("Modèle non reconnu")

    pipeline = Pipeline([
        ("preparation", preparation),
        ("modele", classifieur),
    ])

    with mlflow.start_run(run_name=f"{model}_{C}_{n_estimators}_{max_depth}"):
        pipeline.fit(X_train, y_train)

        probabilites = pipeline.predict_proba(X_test)[:, 1]
        predictions = pipeline.predict(X_test)

        auc = roc_auc_score(y_test, probabilites)
        f1 = f1_score(y_test, predictions)
        accuracy = accuracy_score(y_test, predictions)

        mlflow.log_params({
            "model": model,
            "C": C if model == "logistic" else None,
            "n_estimators": n_estimators if model == "random_forest" else None,
            "max_depth": max_depth if model == "random_forest" else None,
            "test_size": 0.2,
            "random_state": 42,
        })

        mlflow.log_metrics({
            "auc": auc,
            "f1": f1,
            "accuracy": accuracy,
        })

        signature = infer_signature(
            X_test.head(5),
            pipeline.predict(X_test.head(5)),
        )

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="modele",
            signature=signature,
            input_example=X_test.head(5),
            registered_model_name="churn-model",
        )

        print(f"{model} | AUC={auc:.4f} | F1={f1:.4f} | Accuracy={accuracy:.4f}")

        return float(auc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/clients_clean.csv")
    parser.add_argument("--model", default="logistic")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=6)
    args = parser.parse_args()

    entrainer(**vars(args))
