# LLM Preference Prediction — Kaggle: LLM Classification Finetuning

Finetuning of **DeBERTa-v3-small** to predict human preference between two LLM responses, built for the Kaggle competition [LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning).

## The problem

The dataset comes from [Chatbot Arena](https://lmarena.ai/): a user sends the same prompt to two anonymous LLMs and picks the better answer. Given the prompt and both responses, the model must predict the probability that the user prefers **model A**, **model B**, or calls it a **tie**. This is essentially a reward/preference model, the same idea behind RLHF. Evaluation metric: **multi-class log loss**.

- Training data: ~57k head-to-head battles
- Hidden test set: ~25k rows, scored by re-running the notebook offline on Kaggle

## Approach

1. **Parsing** — prompt/response columns are serialized lists of conversation turns; they are joined into plain text.
2. **Input encoding** — a single sequence per battle: `PROMPT: ... RESPONSE A: ... RESPONSE B: ...`, with per-field character budgets so both responses get fair space within `max_len=512` tokens.
3. **Model** — `microsoft/deberta-v3-small` with a new 3-class classification head, finetuned end-to-end with Hugging Face `Trainer` (2 epochs, lr 2e-5, cosine schedule, fp16, stratified 5% validation split).
4. **Offline-ready** — the notebook auto-detects a local copy of the model in `/kaggle/input`, since competition submissions run with internet disabled.
5. **Output** — softmax probabilities written to `submission.csv`.

## Repository contents

- `train.py` — full pipeline as a Python script: data loading, tokenization, training, validation, inference.
- `llm-preference-deberta-finetuning.ipynb` — same pipeline as a Kaggle-ready notebook.

The dataset is not included in the repo: it is downloaded automatically via `kagglehub` when running locally, or available at `/kaggle/input` on Kaggle.

## How to run

**On Kaggle (recommended):** import the notebook into the competition, enable a GPU (T4 x2), add `microsoft/deberta-v3-small` as an offline input, then *Save & Run All* (~2h on T4 x2) and submit `submission.csv` from the version page.

**Locally:**

```bash
pip install torch transformers datasets scikit-learn pandas kagglehub
python train.py
```

Requires a CUDA GPU and Kaggle API credentials for the automatic data download.

## Possible improvements

Longer context (`max_len=1024`), larger backbone (`deberta-v3-base/large`), swap-A/B test-time augmentation to reduce position bias, multi-seed ensembling, label smoothing.
