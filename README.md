# SafeSpeak: multi-class hate speech detection

Classifies text as **Hate Speech**, **Offensive Language**, or **Neither** (neutral). It uses a fine-tuned **BERTweet** (`vinai/bertweet-base`) model behind a Flask web app. The dataset is the labelled Twitter data in `training/labeled_data.csv` (24,783 tweets; `class` 0 = hate, 1 = offensive, 2 = neither).

## Results (20% held-out test set, 4,957 tweets)
| Model | Accuracy | Macro F1 | Hate F1 |
|---|---|---|---|
| TF-IDF + logistic regression (light fallback) | 88.9% | 0.75 | 0.44 |
| **Fine-tuned BERTweet** | **91.85%** | **0.79** | **0.505** |

BERTweet per class: hate 0.50 / offensive 0.95 / neither 0.915 F1. Labellers disagreed on many tweets, so roughly 92-93% is a practical ceiling for this dataset.

## Run locally
    python -m venv multiclass
    multiclass\Scripts\activate          # Windows (Mac/Linux: source multiclass/bin/activate)
    pip install -r requirements-bert.txt
    python app.py                        # http://127.0.0.1:5000

The trained model is not stored in this repository (about 500 MB). Put it in `model/safespeak_best/` (`config.json`, `model.safetensors`, tokenizer files). If that folder is missing, the app falls back to the light model in `model/model.json`, which needs only `requirements.txt`.

## Train
- `training/bert_multiclass.ipynb` is the 3-class BERT notebook adapted from the original binary one.
- The BERTweet model was fine-tuned on a Colab GPU (about 10 minutes) using a notebook that loads `labeled_data.csv`, with the same 80/20 split as the light model.
- `training/train_multiclass.py` retrains the light model.
