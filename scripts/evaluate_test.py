"""EDOS Task A: valutazione finale su test, senza fit o riaddestramento.

Da root progetto (Windows):
  python scripts/evaluate_test.py --model local

Su Colab, dopo aver montato Drive e preparato root e dataset:
  python scripts/evaluate_test.py --model distilbert --checkpoint /content/drive/MyDrive/EDOS-TaskA/backup/distilbert/best_model --batch-size 16

NON scegliere iperparametri sulla base del test. Valutare una sola volta i modelli finalizzati su dev.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["not sexist", "sexist"]


def load_test():
    path = ROOT / "data" / "edos_labelled_aggregated.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset non trovato: {path}")
    df = pd.read_csv(path)
    expected = {"rewire_id", "text", "label_sexist", "split"}
    if not expected.issubset(df.columns):
        raise ValueError(f"Colonne mancanti: {expected - set(df.columns)}")
    test = df.loc[df["split"] == "test", ["rewire_id", "text", "label_sexist"]].copy()
    if len(test) != 4000:
        raise ValueError(f"Test inaspettato: {len(test)} righe (attese 4000)")
    if test.isna().any().any() or test["rewire_id"].duplicated().any():
        raise ValueError("Il test contiene valori mancanti o ID duplicati")
    if not set(test["label_sexist"]).issubset(LABELS):
        raise ValueError("Etichette test inattese")
    return test


def predict_local(test):
    import joblib
    from gensim.models import Word2Vec
    from sklearn.preprocessing import StandardScaler
    import re

    from typing import Any
    out: dict[str, Any] = {}
    base_dir = ROOT / "outputs" / "baselines"
    for name in ("dummy_most_frequent", "tfidf_logreg_balanced"):
        file = base_dir / f"{name}.joblib"
        if not file.is_file():
            raise FileNotFoundError(f"Modello mancante: {file}")
        model = joblib.load(file)
        out[name] = model.predict(test["text"])

    w2v_dir = ROOT / "outputs" / "word2vec"
    w2v_file = w2v_dir / "word2vec_skipgram.model"
    mlp_file = w2v_dir / "word2vec_mlp.joblib"
    if not w2v_file.is_file() or not mlp_file.is_file():
        raise FileNotFoundError(f"File Word2Vec/MLP mancanti nella cartella {w2v_dir}")
    w2v = Word2Vec.load(str(w2v_file))
    saved = joblib.load(mlp_file)
    mlp, scaler = saved["model"], saved["scaler"]
    texts = test["text"].tolist()
    X = np.zeros((len(texts), w2v.vector_size), dtype=np.float32)
    empty = 0
    for i, text in enumerate(texts):
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", str(text).lower())
        vectors = [w2v.wv[token] for token in tokens if token in w2v.wv]
        if vectors:
            X[i] = np.mean(vectors, axis=0)
        else:
            empty += 1
    print(f"Word2Vec: {empty} testi test senza token nel vocabolario.")
    out["word2vec_skipgram_mean_mlp"] = mlp.predict(scaler.transform(X))
    return out


def predict_distilbert(test, checkpoint, batch_size, max_length):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    checkpoint = Path(checkpoint)
    if not (checkpoint / "model.safetensors").exists():
        raise FileNotFoundError(f"Checkpoint mancante: {checkpoint / 'model.safetensors'}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DistilBERT sul dispositivo:", device)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint), local_files_only=True).to(device)
    model.eval()
    results = []
    with torch.inference_mode():
        for start in range(0, len(test), batch_size):
            batch_texts = test["text"].iloc[start:start + batch_size].tolist()
            encoded = tokenizer(batch_texts, truncation=True, max_length=max_length,
                                padding=True, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            ids = logits.argmax(dim=-1).cpu().tolist()
            # Id-to-label is part of the checkpoint saved during training.
            results.extend(model.config.id2label[int(idx)] for idx in ids)
    if not set(results).issubset(LABELS):
        raise ValueError("Le etichette del checkpoint non corrispondono a EDOS Task A")
    return {"distilbert": np.asarray(results)}


def save_metrics(test, predictions, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model_name, pred in predictions.items():
        pred = np.asarray(pred)
        if len(pred) != len(test):
            raise ValueError(f"Predizioni non allineate: {model_name}")
        actual = test["label_sexist"].to_numpy()
        report = classification_report(actual, pred, labels=LABELS, zero_division=0, output_dict=True)
        matrix = confusion_matrix(actual, pred, labels=LABELS)
        row = {
            "model": model_name, "split": "test", "accuracy": accuracy_score(actual, pred),
            "macro_f1": f1_score(actual, pred, labels=LABELS, average="macro", zero_division=0),
            "precision_sexist": report["sexist"]["precision"],
            "recall_sexist": report["sexist"]["recall"],
            "f1_sexist": report["sexist"]["f1-score"],
        }
        summary.append(row)
        printable = test.copy()
        printable["prediction"] = pred
        printable.to_csv(output_dir / f"predictions_{model_name}_test.csv", index=False)
        printable.loc[printable["label_sexist"] != printable["prediction"]].to_csv(
            output_dir / f"errors_{model_name}_test.csv", index=False)
        with (output_dir / f"confusion_{model_name}_test.json").open("w", encoding="utf-8") as fp:
            json.dump({"labels": LABELS, "matrix": matrix.tolist()}, fp, indent=2)
        print(f"\n=== {model_name}: TEST ===")
        print(f"Accuracy: {row['accuracy']:.4f} | Macro F1: {row['macro_f1']:.4f}")
        print("Matrice di confusione (not sexist, sexist):")
        print(matrix)
        print(classification_report(actual, pred, labels=LABELS, zero_division=0))
    pd.DataFrame(summary).to_csv(output_dir / "metrics_test.csv", index=False)
    print(f"\nFile salvati in {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["local", "distilbert"], required=True)
    parser.add_argument("--checkpoint", help="Percorso checkpoint best_model di DistilBERT")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    test = load_test()
    if args.model == "local":
        predictions = predict_local(test)
        out_dir = ROOT / "outputs" / "test_local"
    else:
        if not args.checkpoint:
            parser.error("--checkpoint richiesto con --model distilbert")
        predictions = predict_distilbert(test, args.checkpoint, args.batch_size, args.max_length)
        out_dir = ROOT / "outputs" / "test_distilbert"
    save_metrics(test, predictions, out_dir)


if __name__ == "__main__":
    main()
