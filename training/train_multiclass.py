# Usage: python training/train_multiclass.py training/labeled_data.csv model
# Retrains the 3-class TF-IDF + logistic regression model and writes model/model.json
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from feats import words, chars
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.sparse import hstack
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
X, y = d['tweet'].values, d['class'].values
names = ['Hate Speech', 'Offensive Language', 'Neither (Clean)']
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
def fit(Xa, ya, wmax, cmax):
    wv = TfidfVectorizer(analyzer=words, sublinear_tf=True, min_df=2, max_features=wmax)
    cv = TfidfVectorizer(analyzer=chars, sublinear_tf=True, min_df=3, max_features=cmax)
    A = hstack([wv.fit_transform(Xa), cv.fit_transform(Xa)]).tocsr()
    m = LogisticRegression(C=5, max_iter=3000, class_weight='balanced').fit(A, ya)
    return wv, cv, m
res = {}
for wmax, cmax in [(10000, 20000), (20000, 40000)]:
    wv, cv, m = fit(Xtr, ytr, wmax, cmax)
    p = m.predict(hstack([wv.transform(Xte), cv.transform(Xte)]).tocsr())
    print(wmax, cmax, 'acc %.4f macroF1 %.4f' % (accuracy_score(yte,p), f1_score(yte,p,average='macro')))
    print(classification_report(yte, p, target_names=names, digits=3)); print(confusion_matrix(yte, p))
    res[(wmax,cmax)] = (wv, cv, m, p)
wv, cv, m, p = res[(20000, 40000)]
metrics = dict(accuracy=accuracy_score(yte,p), macro_f1=f1_score(yte,p,average='macro'),
    per_class_f1=list(f1_score(yte,p,average=None)), weighted_f1=f1_score(yte,p,average='weighted'),
    confusion=confusion_matrix(yte,p).tolist(), test_size=len(yte), train_size=len(ytr))
def exp(v, w):
    voc = sorted(v.vocabulary_.items(), key=lambda kv: kv[1])
    return dict(vocab=[k for k,_ in voc], idf=[round(float(x),4) for x in v.idf_])
nw = len(wv.vocabulary_)
coef = m.coef_
model = dict(classes=names, metrics=metrics,
    word=exp(wv,None), char=exp(cv,None),
    word_coef=[[round(float(c),4) for c in coef[k,:nw]] for k in range(3)],
    char_coef=[[round(float(c),4) for c in coef[k,nw:]] for k in range(3)],
    intercept=[float(b) for b in m.intercept_])
json.dump(model, open(out+'/model.json','w'), separators=(',',':'))
# reference probs on test set for parity check
P = m.predict_proba(hstack([wv.transform(Xte[:500]), cv.transform(Xte[:500])]).tocsr())
json.dump(dict(texts=list(Xte[:500]), probs=P.tolist()), open(out+'/ref.json','w'))
print(json.dumps(metrics, indent=1))
