"""Pure-Python inference for the SafeSpeak multi-class model (no torch or sklearn needed)."""
import json, math, os
from feats import words, chars

class SafeSpeakModel:
    def __init__(self, path):
        m = json.load(open(path))
        self.classes = m["classes"]
        self.wvocab = {k: i for i, k in enumerate(m["word"]["vocab"])}
        self.cvocab = {k: i for i, k in enumerate(m["char"]["vocab"])}
        self.widf, self.cidf = m["word"]["idf"], m["char"]["idf"]
        self.wcoef, self.ccoef, self.b = m["word_coef"], m["char_coef"], m["intercept"]
        self.wnames = m["word"]["vocab"]

    @staticmethod
    def _vec(grams, vocab, idf):
        counts = {}
        for g in grams:
            j = vocab.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        v = {j: (1 + math.log(n)) * idf[j] for j, n in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {j: x / norm for j, x in v.items()}

    def predict(self, text):
        vw = self._vec(words(text), self.wvocab, self.widf)
        vc = self._vec(chars(text), self.cvocab, self.cidf)
        z = [self.b[k] + sum(x * self.wcoef[k][j] for j, x in vw.items())
             + sum(x * self.ccoef[k][j] for j, x in vc.items()) for k in range(len(self.classes))]
        mx = max(z); e = [math.exp(v - mx) for v in z]; s = sum(e)
        probs = [v / s for v in e]
        top = probs.index(max(probs))
        cues = sorted(((self.wnames[j], x * self.wcoef[top][j]) for j, x in vw.items()), key=lambda t: -t[1])
        cues = [t for t, w in cues if w > 0 and t not in ("user", "url")][:5]
        return {"label": self.classes[top], "index": top, "probs": probs, "cues": cues}
