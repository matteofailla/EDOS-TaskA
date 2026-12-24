# EDOS — SemEval-2023 Task 10, Subtask A

**Progetto universitario — Elaborazione del Linguaggio Naturale (Deep Learning per Linguaggio e Voce)**

Classificazione binaria di commenti online in lingua inglese: **`sexist`** oppure **`not sexist`**. Il progetto confronta approcci di complessità crescente e analizza gli errori, con particolare attenzione a stereotipi impliciti, negazioni, citazioni e commenti che contestano espressioni sessiste.

## Dataset

Fonte ufficiale: [EDOS — Explainable Detection of Online Sexism](https://github.com/rewire-online/edos).

Riferimento: Kirk et al., *SemEval-2023 Task 10: Explainable Detection of Online Sexism*.

File utilizzato: `data/edos_labelled_aggregated.csv`.

| Split ufficiale | Commenti | Not sexist | Sexist |
|---|---:|---:|---:|
| Train | 14.000 | 10.602 | 3.398 |
| Development | 2.000 | 1.514 | 486 |
| Test | 4.000 | 3.030 | 970 |
| **Totale** | **20.000** | **15.146** | **4.854** |

Gli split ufficiali sono stati mantenuti. I modelli sono stati addestrati sul train, confrontati e selezionati sul development e valutati una volta sul test, senza usare quest'ultimo per scegliere iperparametri. `check_dataset.py` controlla la struttura dei dati, i valori mancanti, i duplicati e le sovrapposizioni di testi tra gli split.

**Nota:** il dataset contiene linguaggio potenzialmente offensivo. I CSV originali non sono inclusi nel repository.

## Modelli confrontati

1. **Dummy Classifier (most frequent)** — baseline che predice sempre la classe prevalente.
2. **TF-IDF + Logistic Regression** — rappresentazione lessicale TF-IDF e classificatore lineare con `class_weight="balanced"`.
3. **Word2Vec Skip-gram + MLP** — embedding Word2Vec addestrati sui soli testi di train, media degli embedding di ogni commento, classificatore MLP.
4. **DistilBERT** — fine-tuning di `distilbert/distilbert-base-uncased` per classificazione binaria; modello selezionato con il miglior Macro F1 sul development.

La metrica principale è il **Macro F1**, adatta a confrontare le prestazioni sulle due classi in presenza di sbilanciamento. Sono inoltre riportati accuracy, precision, recall e matrici di confusione.

## Risultati

### Confronto quantitativo

| Modello | Macro F1 dev | Accuracy test | Macro F1 test |
|---|---:|---:|---:|
| Dummy (most frequent) | 0,4308 | 0,7575 | 0,4310 |
| Word2Vec Skip-gram + MLP | 0,6199 | 0,7153 | 0,6355 |
| TF-IDF + Logistic Regression | 0,7429 | 0,7985 | 0,7399 |
| **DistilBERT** | **0,8015** | **0,8712** | **0,8190** |

Risultati sul test ufficiale (4.000 esempi):

| Modello | Veri negativi | Falsi positivi | Falsi negativi | Veri positivi |
|---|---:|---:|---:|---:|
| Dummy | 3.030 | 0 | 970 | 0 |
| Word2Vec + MLP | 2.366 | 664 | 475 | 495 |
| TF-IDF + Logistic Regression | 2.546 | 484 | 322 | 648 |
| **DistilBERT** | **2.817** | **213** | **302** | **668** |

Le matrici sono espresse considerando `not sexist` come classe negativa e `sexist` come classe positiva.

DistilBERT migliora il Macro F1 test di **0,0791** rispetto a TF-IDF e riduce gli errori complessivi da **806** a **515**. La differenza più marcata riguarda i falsi positivi (484 contro 213); il miglioramento sui falsi negativi è più contenuto (322 contro 302).

### Confronto degli errori sul development

Per gli stessi 2.000 esempi di development, TF-IDF e DistilBERT producono:

| Esito | Esempi |
|---|---:|
| Entrambi corretti | 1.517 |
| TF-IDF errato, DistilBERT corretto | 208 |
| TF-IDF corretto, DistilBERT errato | 92 |
| Entrambi errati | 183 |

L'analisi qualitativa di esempi selezionati suggerisce difficoltà con **negazioni, contestazioni di stereotipi, sarcasmo, riferimenti contestuali e generalizzazioni implicite**. Queste categorie sono interpretazioni degli esempi osservati, non una classificazione manuale esaustiva di tutti gli errori. Le etichette ufficiali sono utilizzate come riferimento per il calcolo delle metriche.

## Ambiente e installazione

È stato utilizzato **Python 3.11** in ambiente virtuale su Windows; DistilBERT è stato addestrato e valutato con GPU NVIDIA T4 su Google Colab.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Su Linux/macOS, attivare l'ambiente con `source .venv/bin/activate`.

Le versioni delle librerie possono incidere sulla riproducibilità: consultare `requirements.txt` e la sezione dedicata a DistilBERT. Per riprodurre esattamente il fine-tuning su un'altra macchina possono essere necessari ulteriori dettagli sull'ambiente Colab.

## Organizzazione degli script

| Script | Funzione |
|---|---|
| `scripts/download_data.py` | Scarica il CSV dalla fonte ufficiale. |
| `scripts/check_dataset.py` | Verifica dataset, split, etichette e duplicati. |
| `scripts/train_baselines.py` | Addestra le baseline Dummy e TF-IDF. |
| `scripts/train_word2vec.py` | Addestra Word2Vec + MLP. |
| `scripts/train_distilbert.py` | Esegue il fine-tuning di DistilBERT. |
| `scripts/compare_errors.py` | Confronta gli errori TF-IDF/DistilBERT sul development. |
| `scripts/evaluate_test.py` | Valuta i modelli salvati sul test set. |

### Preparazione dei dati

Dalla directory principale del progetto:

```powershell
python scripts/download_data.py
python scripts/check_dataset.py
```

### Valutazione dei modelli locali già addestrati

Dopo aver prodotto o ripristinato i file modello in `outputs/baselines/` e `outputs/word2vec/`:

```powershell
python scripts/evaluate_test.py --model local
```

Questo comando valuta **Dummy, TF-IDF e Word2Vec + MLP** e salva i risultati in `outputs/test_local/`. I modelli salvati non sono inclusi nel repository Git.

### DistilBERT: configurazione dell'esperimento

- Modello di partenza: `distilbert/distilbert-base-uncased`
- Seed: `42`
- Epoche: `2`
- Batch size: `8`
- Learning rate: `2e-5`
- Lunghezza massima: `128` token
- Criterio di selezione: miglior **Macro F1 dev** (`0,8014525729761068`, epoca 2)
- Mappatura etichette: `0 = not sexist`, `1 = sexist`

Il fine-tuning completo di DistilBERT è stato eseguito con il seguente comando, dalla directory principale del progetto:

```bash
python scripts/train_distilbert.py --epochs 2 --batch-size 8 --max-length 128 --lr 2e-5
```

L'esperimento è stato eseguito su **Google Colab (GPU Tesla T4)**. Il checkpoint finale (`model.safetensors`, circa 255 MB) è conservato esternamente al repository. La valutazione finale è stata eseguita caricando tale checkpoint, senza ulteriore addestramento, e applicandolo ai 4.000 esempi del test ufficiale. I risultati prodotti sono `metrics_test.json` e `predictions_test.csv`.

Il repository include anche una modalità di inferenza per DistilBERT in `scripts/evaluate_test.py`. Su Colab, dopo aver montato Google Drive, scaricato il dataset e posizionato lo script nel progetto, il comando è:

```bash
python scripts/evaluate_test.py --model distilbert --checkpoint /content/drive/MyDrive/EDOS-TaskA/backup/distilbert/best_model --batch-size 16 --max-length 128
```

L'inferenza restituisce accuracy, Macro F1, classification report e matrice di confusione, e salva le predizioni in `outputs/test_distilbert/`. **Nota di riproducibilità:** questa modalità dello script è disponibile nel repository, ma la sua esecuzione su Colab non è stata verificata separatamente; le metriche finali riportate sopra sono state ottenute con una procedura equivalente in una cella Colab, caricando lo stesso checkpoint.

**Limite attuale della riproduzione:** il checkpoint non è scaricabile direttamente da questo repository. Per rieseguire la valutazione occorre avere accesso al checkpoint salvato esternamente oppure riprodurre il fine-tuning con le impostazioni sopra riportate.

## File generati e versionamento

- `data/*.csv` — dataset scaricato, escluso da Git.
- `outputs/baselines/` — baseline addestrate e metriche locali.
- `outputs/word2vec/` — modello e risultati Word2Vec.
- `outputs/distilbert_pilot/` — risultati di un esperimento preliminare, non confrontabili direttamente con quelli completi.
- `outputs/distilbert/` — predizioni dev del fine-tuning completo.
- `outputs/comparison/` — confronto dei modelli su dev.
- `outputs/test_local/` — valutazione test dei modelli locali.
- `outputs/test_distilbert/` — predizioni e metriche test di DistilBERT.

La cartella `outputs/` è esclusa da Git tramite `.gitignore`: le tabelle principali sono pertanto riportate anche in questo README. I pesi dei modelli e gli altri file generati restano locali o su archiviazione esterna.

## Limiti e sviluppi possibili

- Dataset sbilanciato a favore della classe `not sexist`: per questo l'accuracy va letta insieme al Macro F1 e alle metriche per classe.
- Alcuni messaggi sono brevi, ironici o dipendono da conversazioni non disponibili nel testo isolato.
- Non tutte le frasi offensive sono sessiste, e non tutti gli stereotipi sessisti contengono insulti espliciti.
- Il confronto qualitativo è esplorativo: non equivale a una tassonomia di errori annotata sistematicamente.
- I risultati sono riferiti al dataset e agli split ufficiali di EDOS Task A, senza una misura indipendente della generalizzazione su altri domini.

## Uso di strumenti di intelligenza artificiale

Strumenti di IA generativa sono stati utilizzati come supporto alla progettazione del workflow, alla stesura/revisione di script e documentazione e all'interpretazione preliminare dei risultati. Le esecuzioni degli esperimenti, la verifica dei file generati e il controllo delle metriche sono stati effettuati nell'ambiente di progetto. Il codice e le conclusioni devono essere compresi e verificabili dall'autore prima della consegna.

## Riferimenti

- [Repository ufficiale EDOS](https://github.com/rewire-online/edos)
- Kirk et al., *SemEval-2023 Task 10: Explainable Detection of Online Sexism*.
- [DistilBERT — modello pretrained](https://huggingface.co/distilbert/distilbert-base-uncased)
