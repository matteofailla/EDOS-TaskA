"""EDOS Task A: baseline semplici, valutate ESCLUSIVAMENTE su dev.

Esecuzione dalla root del progetto:
    python scripts/train_baselines.py
"""
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "edos_labelled_aggregated.csv"
OUTPUT = ROOT / "outputs" / "baselines"
LABELS = ["not sexist", "sexist"]


def main():
    if not DATASET.is_file():
        raise SystemExit("Dataset mancante. Esegui: python scripts/download_data.py")

    df = pd.read_csv(DATASET)
    needed = {"rewire_id", "text", "label_sexist", "split"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Colonne assenti: {sorted(needed - set(df.columns))}")
    if df[list(needed)].isna().any().any():
        raise ValueError("Il dataset contiene valori mancanti nelle colonne obbligatorie")

    train = df.loc[df["split"] == "train"].copy()
    dev = df.loc[df["split"] == "dev"].copy()
    if train.empty or dev.empty:
        raise ValueError("Split train o dev vuoto")
    if not set(train["label_sexist"]).issubset(LABELS) or not set(dev["label_sexist"]).issubset(LABELS):
        raise ValueError("Etichette inattese")

    # Il test set NON viene utilizzato in questo script.
    X_train, y_train = train["text"], train["label_sexist"]
    X_dev, y_dev = dev["text"], dev["label_sexist"]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    models = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg_balanced": Pipeline([
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                       max_features=50000, sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced",
                                               random_state=42)),
        ]),
    }

    metrics = []
    for name, model in models.items():
        print(f"\n=== {name} ===")
        model.fit(X_train, y_train)
        predicted = model.predict(X_dev)
        macro_f1 = f1_score(y_dev, predicted, labels=LABELS, average="macro", zero_division=0)
        accuracy = accuracy_score(y_dev, predicted)
        report = classification_report(y_dev, predicted, labels=LABELS,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_dev, predicted, labels=LABELS)
        print(f"Accuracy dev: {accuracy:.4f}")
        print(f"Macro F1 dev: {macro_f1:.4f}")
        print("Matrice di confusione (righe=vere, colonne=predette; ordine: not sexist, sexist):")
        print(matrix)
        print(classification_report(y_dev, predicted, labels=LABELS, zero_division=0))

        metrics.append({
            "model": name,
            "split": "dev",
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "precision_sexist": report["sexist"]["precision"],
            "recall_sexist": report["sexist"]["recall"],
            "f1_sexist": report["sexist"]["f1-score"],
        })
        errors = dev[["rewire_id", "text", "label_sexist"]].copy()
        errors["prediction"] = predicted
        errors = errors.loc[errors["label_sexist"] != errors["prediction"]]
        errors.to_csv(OUTPUT / f"errors_{name}_dev.csv", index=False)
        joblib.dump(model, OUTPUT / f"{name}.joblib")
        with (OUTPUT / f"confusion_{name}_dev.json").open("w", encoding="utf-8") as fp:
            json.dump({"labels": LABELS, "matrix": matrix.tolist()}, fp, indent=2)

    pd.DataFrame(metrics).to_csv(OUTPUT / "metrics_dev.csv", index=False)
    print(f"\nRisultati salvati in: {OUTPUT}")
    print("IMPORTANTE: il test set non e' stato usato.")


if __name__ == "__main__":
    main()
