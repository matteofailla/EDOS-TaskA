"""EDOS Task A: Word2Vec (addestrato su train) + MLP, valutato solo su dev.

Eseguire dalla cartella principale:
    python scripts/train_word2vec.py

Per ridurre la variabilita' di Word2Vec, prima di eseguire impostare:
    PowerShell: $env:PYTHONHASHSEED='42'
"""
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "edos_labelled_aggregated.csv"
OUTPUT = ROOT / "outputs" / "word2vec"
LABELS = ["not sexist", "sexist"]
SEED = 42


def tokenize(text):
    """Tokenizzazione semplice e replicabile, preservando apostrofi interni."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", str(text).lower())


def document_vectors(tokenized_texts, word_model):
    """Media degli embedding delle parole note; vettore nullo se non ne trova."""
    size = word_model.vector_size
    result = np.zeros((len(tokenized_texts), size), dtype=np.float32)
    empty = 0
    for i, tokens in enumerate(tokenized_texts):
        vectors = [word_model.wv[token] for token in tokens if token in word_model.wv]
        if vectors:
            result[i] = np.mean(vectors, axis=0)
        else:
            empty += 1
    return result, empty


def main():
    if not DATASET.is_file():
        raise SystemExit("Dataset mancante. Esegui: python scripts/download_data.py")

    df = pd.read_csv(DATASET)
    required = {"rewire_id", "text", "label_sexist", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Colonne assenti: {sorted(required - set(df.columns))}")

    # Non usiamo le righe test per alcun fit o valutazione intermedia.
    train = df.loc[df["split"] == "train"].copy()
    dev = df.loc[df["split"] == "dev"].copy()
    if train.empty or dev.empty or train[list(required)].isna().any().any() or dev[list(required)].isna().any().any():
        raise ValueError("Train/dev vuoti o con valori mancanti")
    if not set(train["label_sexist"]).issubset(LABELS) or not set(dev["label_sexist"]).issubset(LABELS):
        raise ValueError("Etichette inattese")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train_tokens = [tokenize(text) for text in train["text"]]
    dev_tokens = [tokenize(text) for text in dev["text"]]

    print("Addestramento Word2Vec (Skip-gram) SOLO sui testi di train...")
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=100,
        window=5,
        min_count=2,
        sg=1,               # Skip-gram; sg=0 sarebbe CBOW
        negative=5,
        epochs=15,
        workers=1,         # Più riproducibile, anche se meno rapido
        seed=SEED,
    )
    print(f"Parole nel vocabolario Word2Vec: {len(w2v.wv):,}")

    X_train, missing_train = document_vectors(train_tokens, w2v)
    X_dev, missing_dev = document_vectors(dev_tokens, w2v)
    print(f"Testi senza parole nel vocabolario: train={missing_train}, dev={missing_dev}")

    # Lo scaler apprende media e varianza esclusivamente sul train.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_dev = scaler.transform(X_dev)
    y_train = train["label_sexist"].to_numpy()
    y_dev = dev["label_sexist"].to_numpy()

    # Oversampling solo del train: evita che il classificatore ignori la classe minoritaria.
    rng = np.random.default_rng(SEED)
    classes, counts = np.unique(y_train, return_counts=True)
    target = int(counts.max())
    indices = []
    for cls in classes:
        cls_indices = np.flatnonzero(y_train == cls)
        indices.append(rng.choice(cls_indices, size=target, replace=len(cls_indices) < target))
    balanced_indices = np.concatenate(indices)
    rng.shuffle(balanced_indices)

    print("Addestramento rete neurale MLP su vettori medi Word2Vec...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation="relu",
        solver="adam",
        batch_size=128,
        alpha=0.001,
        max_iter=40,
        n_iter_no_change=8,
        random_state=SEED,
    )
    mlp.fit(X_train[balanced_indices], y_train[balanced_indices])
    predicted = mlp.predict(X_dev)

    accuracy = accuracy_score(y_dev, predicted)
    macro_f1 = f1_score(y_dev, predicted, labels=LABELS, average="macro", zero_division=0)
    report = classification_report(y_dev, predicted, labels=LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_dev, predicted, labels=LABELS)
    print("\n=== word2vec_skipgram_mean_mlp ===")
    print(f"Accuracy dev: {accuracy:.4f}")
    print(f"Macro F1 dev: {macro_f1:.4f}")
    print("Matrice di confusione (righe=vere, colonne=predette; ordine: not sexist, sexist):")
    print(matrix)
    print(classification_report(y_dev, predicted, labels=LABELS, zero_division=0))

    errors = dev[["rewire_id", "text", "label_sexist"]].copy()
    errors["prediction"] = predicted
    errors.loc[errors["label_sexist"] != errors["prediction"]].to_csv(
        OUTPUT / "errors_word2vec_mlp_dev.csv", index=False)
    predictions = dev[["rewire_id", "text", "label_sexist"]].copy()
    predictions["prediction"] = predicted
    predictions.to_csv(OUTPUT / "predictions_word2vec_mlp_dev.csv", index=False)

    pd.DataFrame([{
        "model": "word2vec_skipgram_mean_mlp", "split": "dev",
        "accuracy": accuracy, "macro_f1": macro_f1,
        "precision_sexist": report["sexist"]["precision"],
        "recall_sexist": report["sexist"]["recall"],
        "f1_sexist": report["sexist"]["f1-score"],
    }]).to_csv(OUTPUT / "metrics_dev.csv", index=False)
    with (OUTPUT / "confusion_word2vec_mlp_dev.json").open("w", encoding="utf-8") as fp:
        json.dump({"labels": LABELS, "matrix": matrix.tolist()}, fp, indent=2)

    w2v.save(str(OUTPUT / "word2vec_skipgram.model"))
    joblib.dump({"model": mlp, "scaler": scaler}, OUTPUT / "word2vec_mlp.joblib")
    print(f"\nRisultati salvati in: {OUTPUT}")
    print("IMPORTANTE: il test set non e' stato usato.")


if __name__ == "__main__":
    main()
