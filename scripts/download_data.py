"""Scarica il dataset etichettato ufficiale EDOS."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/rewire-online/edos/main/data/edos_labelled_aggregated.csv"
TARGET = Path(__file__).resolve().parents[1] / "data" / "edos_labelled_aggregated.csv"


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Dataset già presente: {TARGET}")
        return
    print("Scaricamento dataset EDOS...")
    urlretrieve(URL, TARGET)
    print(f"Dataset salvato: {TARGET}")


if __name__ == "__main__":
    main()
