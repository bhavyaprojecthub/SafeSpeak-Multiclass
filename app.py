from flask import Flask, request, render_template
import os
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Use the fine-tuned BERT model if its folder exists (model/safespeak_best), else the light built-in model.
BERT_DIR = os.path.join(BASE_DIR, "model", "safespeak_best")
if os.path.isdir(BERT_DIR):
    from bert_classifier import BertSafeSpeak
    model = BertSafeSpeak(BERT_DIR)
    print("Loaded fine-tuned BERT model")
else:
    from classifier import SafeSpeakModel
    model = SafeSpeakModel(os.path.join(BASE_DIR, "model", "model.json"))
    print("Loaded lightweight model (no BERT folder found)")

# Display settings per class, in the model's class order
CLASS_STYLE = [
    {"name": "Hate Speech", "status": "Hate Speech Detected", "color": "#ff5d7a"},
    {"name": "Offensive Language", "status": "Offensive Language Detected", "color": "#ffb547"},
    {"name": "Neither", "status": "No Hate or Offensive Language Detected", "color": "#22f0cf"},
]

def predict(text):
    r = model.predict(text)
    scores = [
        {**CLASS_STYLE[i], "pct": round(p * 100, 2), "top": i == r["index"]}
        for i, p in enumerate(r["probs"])
    ]
    top = scores[r["index"]]
    return top["status"], top["pct"], top["color"], scores, r["cues"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/demo", methods=["GET", "POST"])
def demo():
    ctx = dict(prediction=None, confidence=None, color=None, scores=[], cues=[])
    if request.method == "POST":
        text = request.form["text"]
        if text.strip():
            p, c, col, scores, cues = predict(text)
            ctx.update(prediction=p, confidence=c, color=col, scores=scores, cues=cues)
    return render_template("demo.html", **ctx)

@app.route("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html")

if __name__ == "__main__":
    app.run(debug=True)
