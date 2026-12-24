"""Primi controlli sui dati EDOS (senza addestrare modelli)."""
from pathlib import Path
import pandas as pd

FILE = Path(__file__).resolve().parents[1] / "data" / "edos_labelled_aggregated.csv"
COLUMNS = ["rewire_id", "text", "label_sexist", "split"]
SPLITS = {"train", "dev", "test"}
LABELS = {"sexist", "not sexist"}


def main():
    if not FILE.exists():
        raise SystemExit("Dataset mancante. Esegui prima: python scripts/download_data.py")
    df = pd.read_csv(FILE)
    print("Righe:", len(df))
    print("Colonne:", list(df.columns))
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise SystemExit(f"Colonne obbligatorie assenti: {sorted(missing)}")
    print("\nValori mancanti nelle colonne utilizzate:")
    print(df[COLUMNS].isna().sum().to_string())
    print("\nDistribuzione per split e classe:")
    print(pd.crosstab(df["split"], df["label_sexist"], margins=True).to_string())
    print("\nID duplicati:", df["rewire_id"].duplicated().sum())
    print("Testi identici ripetuti (tutto il dataset):", df["text"].duplicated().sum())
    print("\nSplit imprevisti:", sorted(set(df["split"].dropna()) - SPLITS))
    print("Etichette impreviste:", sorted(set(df["label_sexist"].dropna()) - LABELS))
    for first, second in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        a = set(df.loc[df["split"] == first, "text"].dropna())
        b = set(df.loc[df["split"] == second, "text"].dropna())
        overlap = len(a & b)
        print(f"Testi identici tra {first} e {second}: {overlap}")
    print("\nNessun dato è stato modificato: questi sono soltanto controlli iniziali.")


if __name__ == "__main__":
    main()
