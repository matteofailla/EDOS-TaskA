# EDOS — SemEval 2023 Task 10A

Progetto universitario: classificazione binaria del sessismo in testi inglesi.

## Origine dei dati

Dataset ufficiale: https://github.com/rewire-online/edos

Citazione: Kirk et al., *SemEval-2023 Task 10: Explainable Detection of Online Sexism*.

## Ambiente

Richiede Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Avvio

```bash
python scripts/download_data.py
python scripts/check_dataset.py
```

I dati non sono inclusi nel repository: `download_data.py` li scarica dalla fonte ufficiale. Lo script `check_dataset.py` controlla campi, etichette, split, conteggi, duplicati e sovrapposizioni di testi.

## Stato

Fase 1: esplorazione e verifica del dataset. Modelli, metriche, risultati e dichiarazione d'uso di strumenti AI saranno documentati nelle fasi successive prima della consegna. Per ora non è presente alcun training.
