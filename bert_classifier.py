"""Inference for the fine-tuned BERTweet / BERT 3-class model saved by the Colab notebook."""
import html, re
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def norm(t):  # identical to the preprocessing used in training
    t = html.unescape(t)
    t = re.sub(r"https?://\S+", "HTTPURL", t)
    t = re.sub(r"@\w+", "@USER", t)
    return re.sub(r"^(RT @USER:?\s*)+", "", t).strip()

class BertSafeSpeak:
    def __init__(self, path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_tweet = "bertweet" in open(f"{path}/config.json").read().lower() or "bertweet" in path.lower()
        self.tok = AutoTokenizer.from_pretrained(path, use_fast=not is_tweet)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.classes = ["Hate Speech", "Offensive Language", "Neither (Clean)"]

    def predict(self, text):
        enc = self.tok(norm(text), truncation=True, max_length=96, return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(**enc).logits.float(), -1)[0].tolist()
        top = probs.index(max(probs))
        return {"label": self.classes[top], "index": top, "probs": probs, "cues": []}
