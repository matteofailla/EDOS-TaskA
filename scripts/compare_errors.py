"""Confronta le predizioni TF-IDF + Logistic Regression e DistilBERT sul solo dev.

Eseguire dalla root del progetto:
    python scripts/compare_errors.py

Non carica ne' utilizza il test set.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "edos_labelled_aggregated.csv"
TFIDF_MODEL = ROOT / "outputs" / "baselines" / "tfidf_logreg_balanced.joblib"
DISTILBERT_PREDS = ROOT / "outputs" / "distilbert" / "predictions_dev.csv"
OUT = ROOT / "outputs" / "comparison"
LABELS = {"sexist", "not sexist"}


def main():
    for file in (DATASET, TFIDF_MODEL, DISTILBERT_PREDS):
        if not file.is_file():
            raise FileNotFoundError(f"File mancante: {file}")

    dataset = pd.read_csv(DATASET)
    needed = {"rewire_id", "text", "label_sexist", "split"}
    if not needed.issubset(dataset.columns):
        raise ValueError(f"Colonne dataset mancanti: {needed - set(dataset.columns)}")
    dev = dataset.loc[dataset["split"] == "dev", ["rewire_id", "text", "label_sexist"]].copy()
    if dev["rewire_id"].duplicated().any():
        raise ValueError("rewire_id duplicati nel dev")
    if dev.empty:
        raise ValueError("Dev vuoto")

    preds = pd.read_csv(DISTILBERT_PREDS)
    required_preds = {"rewire_id", "label_sexist", "prediction"}
    if not required_preds.issubset(preds.columns):
        raise ValueError(f"Colonne predizioni DistilBERT mancanti: {required_preds - set(preds.columns)}")
    if preds["rewire_id"].duplicated().any():
        raise ValueError("rewire_id duplicati nelle predizioni DistilBERT")
    if len(preds) != len(dev) or set(preds["rewire_id"]) != set(dev["rewire_id"]):
        raise ValueError("Le predizioni DistilBERT non corrispondono esattamente agli ID del dev ufficiale")

    # Merge univoco su ID: non assumiamo che i CSV abbiano lo stesso ordine.
    compare = dev.merge(
        preds[["rewire_id", "label_sexist", "prediction"]].rename(
            columns={"label_sexist": "distilbert_true", "prediction": "distilbert_pred"}
        ),
        on="rewire_id", how="inner", validate="one_to_one",
    )
    if not compare["label_sexist"].equals(compare["distilbert_true"]):
        raise ValueError("Etichette reali diverse tra il dataset e predictions_dev.csv")
    if not set(compare["distilbert_pred"]).issubset(LABELS):
        raise ValueError("Etichette predette da DistilBERT non valide")
    if compare["text"].isna().any():
        raise ValueError("Testo mancante")

    tfidf = joblib.load(TFIDF_MODEL)
    compare["tfidf_pred"] = tfidf.predict(compare["text"])
    compare["tfidf_correct"] = compare["tfidf_pred"] == compare["label_sexist"]
    compare["distilbert_correct"] = compare["distilbert_pred"] == compare["label_sexist"]

    def scenario(row):
        if row.tfidf_correct and row.distilbert_correct:
            return "entrambi_corretti"
        if not row.tfidf_correct and row.distilbert_correct:
            return "corretto_da_distilbert"
        if row.tfidf_correct and not row.distilbert_correct:
            return "peggiorato_da_distilbert"
        return "entrambi_errati"

    compare["scenario"] = compare.apply(scenario, axis=1)
    expected = ["entrambi_corretti", "corretto_da_distilbert", "peggiorato_da_distilbert", "entrambi_errati"]
    counts = compare["scenario"].value_counts().reindex(expected, fill_value=0)

    print("\n=== CONFRONTO SU DEV (test escluso) ===")
    for name, col in (("TF-IDF + Logistic Regression", "tfidf_pred"), ("DistilBERT", "distilbert_pred")):
        print(f"{name}: accuracy={accuracy_score(compare['label_sexist'], compare[col]):.4f}, "
              f"macro F1={f1_score(compare['label_sexist'], compare[col], average='macro'):.4f}")

    print("\n=== ESITI SUGLI STESSI COMMENTI ===")
    for name in expected:
        print(f"{name}: {counts[name]}")
    print(f"\nDifferenza netta di errori a favore di DistilBERT: "
          f"{counts['corretto_da_distilbert'] - counts['peggiorato_da_distilbert']}")

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["rewire_id", "text", "label_sexist", "tfidf_pred", "distilbert_pred", "scenario"]
    compare[cols].to_csv(OUT / "comparison_dev.csv", index=False, encoding="utf-8-sig")
    for scenario_name in expected:
        compare.loc[compare["scenario"] == scenario_name, cols].to_csv(
            OUT / f"{scenario_name}.csv", index=False, encoding="utf-8-sig"
        )
    counts.rename_axis("scenario").reset_index(name="count").to_csv(
        OUT / "summary.csv", index=False
    )
    print(f"\nFile di confronto salvati in: {OUT}")


if __name__ == "__main__":
    main()
