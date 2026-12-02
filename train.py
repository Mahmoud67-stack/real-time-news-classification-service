"""Evaluate lexical and fine-tuned transformer baselines on AG News."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATASET = "fancyzhx/ag_news"
DATA_REV = "eb185aade064a813bc0b7f42de02595523103ca4"
MODEL = "google/bert_uncased_L-2_H-128_A-2"
MODEL_REV = "30b0a37ccaaa32f332884b96992754e246e48c5f"


def sample(split, count, seed):
    path = hf_hub_download(
        DATASET, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REV
    )
    table = pq.read_table(path, columns=["text", "label"])
    if not 4 <= count <= len(table):
        raise ValueError("sample size exceeds split or is below four")
    labels = table["label"].to_numpy()
    rng = np.random.default_rng(seed)
    ids = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(labels == label), count // 4 + (label < count % 4), replace=False
            )
            for label in range(4)
        ]
    )
    rng.shuffle(ids)
    rows = table.take(ids).to_pydict()
    return rows["text"], rows["label"]


def quality(labels, predicted):
    return {
        "accuracy": accuracy_score(labels, predicted),
        "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),
    }


def fit_transformer(texts, labels, test, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=MODEL_REV, use_safetensors=True, trust_remote_code=False, num_labels=4
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for _ in range(3):
        for ids in torch.randperm(len(texts)).split(32):
            batch = tokenizer(
                [texts[i] for i in ids],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            )
            batch["labels"] = torch.tensor([labels[i] for i in ids])
            optimizer.zero_grad()
            model(**batch).loss.backward()
            optimizer.step()

    def inference():
        outcomes = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(test), 32):
                batch = tokenizer(
                    test[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=96,
                    return_tensors="pt",
                )
                outcomes.extend(model(**batch).logits.argmax(-1).tolist())
        return outcomes

    plain = inference()
    # Lossy checkpoint compression. Restore to FP32 for CPU inference.
    packed = {
        name: value.half() if value.is_floating_point() else value
        for name, value in model.state_dict().items()
    }
    model.load_state_dict(packed)
    compressed = inference()
    return model, tokenizer, packed, plain, compressed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    texts, labels = sample("train", args.train, args.seed)
    test, actual = sample("test", args.test, args.seed + 1)
    lexical = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000),
        LogisticRegression(max_iter=500, random_state=args.seed),
    )
    lexical.fit(texts, labels)
    model, tokenizer, packed, plain, compressed = fit_transformer(texts, labels, test, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(lexical, args.output / "lexical.joblib")
    torch.save(packed, args.output / "bert-half.pt")
    torch.save(model.state_dict(), args.output / "bert-restored-fp32.pt")
    tokenizer.save_pretrained(args.output / "tokenizer")
    model.config.save_pretrained(args.output / "tokenizer")

    def size(name):
        return (args.output / name).stat().st_size

    report = {
        "dataset_revision": DATA_REV,
        "checkpoint_revision": MODEL_REV,
        "train_rows": len(labels),
        "test_rows": len(actual),
        "lexical": quality(actual, lexical.predict(test)),
        "bert_fp32": quality(actual, plain),
        "bert_packed": quality(actual, compressed),
        "packed_checkpoint_bytes": size("bert-half.pt"),
        "restored_checkpoint_bytes": size("bert-restored-fp32.pt"),
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
