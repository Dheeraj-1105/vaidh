"""CPU fine-tuning experiment. Uses only train labels and dev selection."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from meetings import data, labels, truth, report

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37"
MAX_LENGTH = 192
BATCH = 16
SEED = 42
ARTIFACT = Path("bert_roles")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def encode(tokenizer, items):
    # Span is first sequence. Previous and following transcript context is
    # second sequence; explicit separator preserves context order.
    spans = [r[2][0] for r in items]
    contexts = [r[2][1] + " [SEP] " + r[2][2] for r in items]
    return tokenizer(spans, contexts, max_length=MAX_LENGTH, truncation="longest_first",
                     padding=True, return_tensors="pt")


@torch.inference_mode()
def infer(model, features):
    model.eval()
    preds = []
    n = features["input_ids"].shape[0]
    for i in range(0, n, BATCH):
        pred = model(**{k: v[i:i+BATCH] for k,v in features.items()}).logits.argmax(dim=1)
        preds.extend(pred.cpu().tolist())
    return np.array(preds)


def predict_items(items):
    tokenizer = AutoTokenizer.from_pretrained(ARTIFACT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ARTIFACT, local_files_only=True, use_safetensors=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return infer(model, encode(tokenizer, items))


def main(epochs):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    started = time.perf_counter()
    trainset, dev = list(data("train")), list(data("dev"))
    print("Train spans:", len(trainset), "Dev spans:", len(dev), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, trust_remote_code=False,
        num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={s:i for i,s in enumerate(labels)})
    x, dx = encode(tokenizer, trainset), encode(tokenizer, dev)
    y = torch.tensor(truth(trainset),dtype=torch.long)
    # The pretrained encoder has an initially random classification head.
    initial = {k:v.detach().clone() for k,v in model.state_dict().items()}
    initial_dev = infer(model, dx)
    # Use train frequencies only. Inverse square root weighting is clipped
    # to limit dominance of rare labels.
    counts = torch.bincount(y,minlength=len(labels)).clamp(min=1)
    weights = counts.float().mean().sqrt()/counts.float().sqrt()
    weights = weights.clamp(.5,3.)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    best = -1.
    selected = None
    best_params = None
    for epoch in range(1,epochs+1):
        model.train()
        losses = []
        for ix in torch.randperm(len(y), generator=generator).split(BATCH):
            optimizer.zero_grad()
            logits = model(**{k:v[ix] for k,v in x.items()}).logits
            loss = torch.nn.functional.cross_entropy(logits,y[ix],weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        pred = infer(model,dx)
        f1 = report(dev,pred)['macro avg']['f1-score']
        history.append([epoch,float(np.mean(losses)),float(f1)])
        print(f"Epoch {epoch}/{epochs} | loss {np.mean(losses):.4f} | dev macro-F1 {f1:.4f}",flush=True)
        if f1 > best:
            best, selected = f1, epoch
            best_params = {k:v.detach().clone() for k,v in model.state_dict().items()}
    # Public split loaded only after dev choice; do not use its scores to
    # select weights or alter settings.
    model.load_state_dict(best_params)
    tuned_dev = infer(model,dx)
    model.save_pretrained(ARTIFACT, safe_serialization=True)
    tokenizer.save_pretrained(ARTIFACT)
    test = list(data("public_eval"))
    tx = encode(tokenizer,test)
    tuned_test = infer(model,tx)
    model.load_state_dict(initial)
    initial_test = infer(model,tx)
    log = dict(model=MODEL,revision=REVISION,selected=selected,history=history,
               seed=SEED,max_length=MAX_LENGTH,context_radius=135,lr=3e-4,
               batch_size=BATCH,train_count=len(trainset),dev_count=len(dev),
               public_count=len(test),seconds=round(time.perf_counter()-started,3))
    for split,items,first,last in (("dev",dev,initial_dev,tuned_dev),("public_eval",test,initial_test,tuned_test)):
        log[split]={}
        for stage,preds in (("initial",first),("tuned",last)):
            log[split][stage]=report(items,preds)
            with open(f"bert_{split}_{stage}.jsonl","w",encoding="utf-8") as out:
                for (mid,s,_),p in zip(items,preds):
                    print(json.dumps([mid,s["span_id"],s["label"],labels[int(p)]]),file=out)
    # Publish activation marker last, after evaluation and save succeed.
    temp=Path("roles_bert.tmp")
    temp.write_text(json.dumps(log,indent=2),encoding="utf-8")
    temp.replace("roles_bert.json")
    print("Public initial macro-F1:", log["public_eval"]["initial"]["macro avg"]["f1-score"])
    print("Public tuned macro-F1:", log["public_eval"]["tuned"]["macro avg"]["f1-score"])
    print("Finished. Restart Vaidh to activate the pretrained classifier.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=6)
    args=parser.parse_args()
    if args.epochs<1:parser.error("epochs must be positive")
    main(args.epochs)
