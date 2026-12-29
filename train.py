"""
LLM Classification Finetuning (Kaggle) — DeBERTa-v3-small
Predicts human preference between two LLM responses: A wins, B wins, or tie.
Same pipeline as the notebook, as a plain Python script.

Usage: python train.py
Requires: torch, transformers, datasets, scikit-learn, pandas, kagglehub (for local data download)
"""

import os
import glob
import json
import ast
import random
import inspect

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)


# ----------------------------- Config -----------------------------

class CFG:
    seed = 42
    model_fallback = "microsoft/deberta-v3-small"  # used if no offline copy is found
    max_len = 512          # increase (e.g. 1024) for better score, slower training
    epochs = 2
    lr = 2e-5
    batch_size = 8
    grad_accum = 2
    warmup_ratio = 0.05
    val_size = 0.05        # validation split
    # character budgets to balance prompt / response A / response B
    prompt_chars = 500
    resp_chars = 800


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- Paths ------------------------------

def get_data_dir() -> str:
    """Kaggle input dir if available, otherwise download via kagglehub."""
    data_dir = "/kaggle/input/llm-classification-finetuning"
    if not os.path.exists(data_dir):
        import kagglehub
        data_dir = kagglehub.competition_download("llm-classification-finetuning")
    return data_dir


def find_offline_model() -> str | None:
    """Look for a local DeBERTa copy in /kaggle/input (submissions run offline)."""
    for cfg_path in glob.glob("/kaggle/input/**/config.json", recursive=True):
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            if "deberta" in str(cfg.get("model_type", "")).lower():
                return os.path.dirname(cfg_path)
        except Exception:
            pass
    return None


# --------------------------- Data prep ----------------------------

def parse_field(x) -> str:
    """prompt/response columns are serialized lists of turns; join them into text."""
    if not isinstance(x, str):
        return ""
    try:
        parts = json.loads(x)
    except Exception:
        try:
            parts = ast.literal_eval(x)
        except Exception:
            return x
    if isinstance(parts, list):
        return "\n".join(str(p) if p is not None else "" for p in parts)
    return str(parts)


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " [...]"


def build_text(p: str, a: str, b: str) -> str:
    return (f"PROMPT: {clip(p, CFG.prompt_chars)}\n\n"
            f"RESPONSE A: {clip(a, CFG.resp_chars)}\n\n"
            f"RESPONSE B: {clip(b, CFG.resp_chars)}")


# ----------------------------- Main -------------------------------

def main():
    set_seed(CFG.seed)
    print("GPU available:", torch.cuda.is_available())

    data_dir = get_data_dir()
    print("Data dir:", data_dir)

    model_path = find_offline_model() or CFG.model_fallback
    print("Model:", model_path)

    # Load and parse data
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    print("Train:", train.shape, "Test:", test.shape)

    for df in (train, test):
        for col in ("prompt", "response_a", "response_b"):
            df[col] = df[col].apply(parse_field)

    # Label: 0 = A wins, 1 = B wins, 2 = tie
    train["label"] = np.argmax(
        train[["winner_model_a", "winner_model_b", "winner_tie"]].values, axis=1)

    # Tokenization
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def tokenize_fn(batch):
        texts = [build_text(p, a, b) for p, a, b in
                 zip(batch["prompt"], batch["response_a"], batch["response_b"])]
        return tokenizer(texts, truncation=True, max_length=CFG.max_len)

    tr_df, va_df = train_test_split(train, test_size=CFG.val_size,
                                    stratify=train["label"], random_state=CFG.seed)
    cols = ["prompt", "response_a", "response_b"]

    ds_tr = Dataset.from_pandas(tr_df[cols + ["label"]], preserve_index=False).map(
        tokenize_fn, batched=True, remove_columns=cols)
    ds_va = Dataset.from_pandas(va_df[cols + ["label"]], preserve_index=False).map(
        tokenize_fn, batched=True, remove_columns=cols)
    ds_te = Dataset.from_pandas(test[cols], preserve_index=False).map(
        tokenize_fn, batched=True, remove_columns=cols)

    # Model + Trainer
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3).float()  # force float32 weights

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        return {"log_loss": log_loss(labels, probs, labels=[0, 1, 2])}

    args_kw = dict(
        output_dir="out",
        num_train_epochs=CFG.epochs,
        learning_rate=CFG.lr,
        per_device_train_batch_size=CFG.batch_size,
        per_device_eval_batch_size=CFG.batch_size * 2,
        gradient_accumulation_steps=CFG.grad_accum,
        warmup_ratio=CFG.warmup_ratio,
        lr_scheduler_type="cosine",
        fp16=False,  # float32: the mixed-precision run stayed at chance level
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        report_to="none",
        seed=CFG.seed,
    )
    # compatibility across transformers versions (eval_strategy vs evaluation_strategy)
    sig = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in sig:
        args_kw["evaluation_strategy"] = args_kw.pop("eval_strategy")
    args_kw = {k: v for k, v in args_kw.items() if k in sig}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**args_kw),
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    # Train + validate
    trainer.train()
    print(trainer.evaluate())

    # Predict test set and write submission
    logits = trainer.predict(ds_te).predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()

    sub = pd.DataFrame({
        "id": test["id"],
        "winner_model_a": probs[:, 0],
        "winner_model_b": probs[:, 1],
        "winner_tie": probs[:, 2],
    })
    sub.to_csv("submission.csv", index=False)
    print("Saved submission.csv")
    print(sub.head())


if __name__ == "__main__":
    main()
