"""EDOS Task A: GPU/CPU DistilBERT fine-tuning.

Usage (from repository root):
    python scripts/train_distilbert.py --pilot
    python scripts/train_distilbert.py

The official TEST split is never read for training, validation or selection.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / 'data' / 'edos_labelled_aggregated.csv'
MODEL_NAME = 'distilbert/distilbert-base-uncased'
LABELS = {'not sexist': 0, 'sexist': 1}

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        tokens = self.tokenizer(
            self.texts[index], truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt')
        return {key: value.squeeze(0) for key, value in tokens.items()} | {
            'labels': torch.tensor(self.labels[index], dtype=torch.long)}


def evaluate(model, loader, device):
    model.eval()
    true, predicted = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            loss_sum += float(output.loss) * batch['labels'].size(0)
            true.extend(batch['labels'].cpu().numpy().tolist())
            predicted.extend(output.logits.argmax(dim=-1).cpu().numpy().tolist())
    return {
        'loss': loss_sum / len(true),
        'accuracy': accuracy_score(true, predicted),
        'macro_f1': f1_score(true, predicted, average='macro', zero_division=0),
    }, np.array(true), np.array(predicted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true', help='Small stratified pilot; not a final model')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f'Dataset missing: {DATASET_PATH}; run download_data.py first.')
    torch.set_num_threads(max(1, args.threads))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Dispositivo:', device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))

    data = pd.read_csv(DATASET_PATH)
    required = {'rewire_id', 'text', 'label_sexist', 'split'}
    if not required.issubset(data.columns):
        raise ValueError(f'Missing columns: {required.difference(data.columns)}')
    train = data.loc[data['split'] == 'train'].copy()
    dev = data.loc[data['split'] == 'dev'].copy()
    if args.pilot:
        # Stratified fractions preserve approximately the official class balance.
        train = train.groupby('label_sexist', group_keys=False).sample(frac=0.1, random_state=42)
        dev = dev.groupby('label_sexist', group_keys=False).sample(frac=0.25, random_state=42)
    print('Train:', len(train), 'Dev:', len(dev), '(test escluso)')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = TextDataset(train['text'], train['label_sexist'].map(LABELS), tokenizer, args.max_length)
    dev_ds = TextDataset(dev['text'], dev['label_sexist'].map(LABELS), tokenizer, args.max_length)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    dev_dl = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label={0:'not sexist',1:'sexist'}, label2id=LABELS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_dl) * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1,int(.1*total_steps)), num_training_steps=total_steps)
    output = ROOT / 'outputs' / ('distilbert_pilot' if args.pilot else 'distilbert')
    output.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative = 0.0
        for step, batch in enumerate(train_dl, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            result = model(**batch)
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            schedule.step()
            cumulative += float(result.loss.detach())
            if step % 100 == 0:
                print(f'Epoca {epoch}/{args.epochs} | batch {step}/{len(train_dl)} | train loss media {cumulative/step:.4f}', flush=True)

        metrics, actual, predicted = evaluate(model, dev_dl, device)
        print(f'Epoca {epoch}: dev accuracy={metrics["accuracy"]:.4f}, macro F1={metrics["macro_f1"]:.4f}')
        history.append({'epoch':epoch,'train_loss':cumulative/len(train_dl),**metrics})
        if metrics['macro_f1'] > best_f1:
            best_f1 = metrics['macro_f1']
            model.save_pretrained(output / 'best_model')
            tokenizer.save_pretrained(output / 'best_model')
            pd.DataFrame({'rewire_id':dev['rewire_id'].values,'text':dev['text'].values,
                          'label_sexist':dev['label_sexist'].values,
                          'prediction':np.where(predicted==1,'sexist','not sexist')}).to_csv(
                              output/'predictions_dev.csv',index=False, encoding='utf-8-sig')
            print('Matrice di confusione (not sexist, sexist):')
            print(confusion_matrix(actual, predicted, labels=[0,1]))
            print(classification_report(actual,predicted,labels=[0,1],
                  target_names=['not sexist','sexist'],zero_division=0))
    pd.DataFrame(history).to_csv(output/'history.csv',index=False)
    with open(output/'config.json','w',encoding='utf-8') as fp:
        json.dump({'model':MODEL_NAME,'pilot':args.pilot,'epochs':args.epochs,
                   'batch_size':args.batch_size,'max_length':args.max_length,
                   'lr':args.lr,'seed':42,'best_macro_f1_dev':best_f1}, fp, indent=2)
    print('Salvato in', output)
    if args.pilot:
        print('PILOT: questi risultati NON sono confrontabili direttamente con le baseline sul dev completo.')

if __name__ == '__main__':
    main()
