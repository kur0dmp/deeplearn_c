import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
data = Path(os.getenv("A2_DATA", root.parent))
models = root / "models"
results = root / "results"
models.mkdir(exist_ok=True)
results.mkdir(exist_ok=True)
threadpool_limits(3)

def save(name, obj):
    (results / (name + ".json")).write_text(json.dumps(obj, indent=2), encoding="utf8")

def cutoff(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])

def measure(y, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0,1]).ravel())
    return dict(AP=float(average_precision_score(y, scores)), F1=2*tp/max(2*tp+fp+fn,1),
                precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), FPR=fp/(fp+tn),
                counts=[tn,fp,fn,tp], threshold=threshold)

def urls():
    df = pd.read_csv(data / "urls.zip", usecols=["URL","Domain","label"])
    df["y"] = 1 - df.label
    df.Domain = df.Domain.str.lower()
    def split(frame, fraction):
        groups = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
        left, right = next(groups.split(frame, groups=frame.Domain))
        return frame.iloc[left], frame.iloc[right]
    train, rest = split(df, .30)
    val, test = split(rest, .50)
    return train, val, test

def fit_text(train, val, settings, normalize=False):
    def text(frame):
        s = frame.URL
        if normalize:
            s = s.str.lower().str.replace(r"^https?://", "", regex=True)
            s = s.str.replace(r"^www[.]", "", regex=True).str.rstrip("/")
        return s
    vector = TfidfVectorizer(analyzer="char", ngram_range=(3,5), lowercase=False,
                             min_df=5, max_features=80000, dtype=np.float32)
    x = vector.fit_transform(text(train))
    v = vector.transform(text(val))
    best = -1
    trials = {}
    for c in settings:
        model = LogisticRegression(C=c, solver="liblinear", class_weight="balanced",
                                   max_iter=250, random_state=42).fit(x, train.y)
        scores = model.predict_proba(v)[:,1]
        ap = float(average_precision_score(val.y, scores))
        print("normalized" if normalize else "raw", c, ap, flush=True)
        trials[c] = ap
        if ap > best:
            best = ap
            chosen = (vector, model, cutoff(val.y, scores))
    return chosen, trials

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    train, val, test = urls()
    frames = [train,val,test]
    domains = [set(frame.Domain) for frame in frames]
    overlap = [len(domains[i] & domains[j]) for i,j in [(0,1),(0,2),(1,2)]]
    assert not any(overlap)
    df = pd.concat(frames)
    stats = {}
    for label, frame in df.groupby("y"):
        s = frame.URL.str.lower()
        name = ["Legitimate","Phishing"][label]
        stats[name] = [len(frame), float(s.str.startswith("https://").mean()),
                       float(s.str.contains("www.", regex=False).mean()), float(s.str.len().median())]
        plt.hist(s.str.len().clip(upper=150), bins=np.arange(0,156,5), alpha=.65, label=name)
    plt.legend()
    plt.xlabel("URL characters (150 and above grouped)")
    plt.ylabel("Rows")
    plt.tight_layout()
    plt.savefig(results / "lengths.png")
    save("urls", dict(classes=stats, domains=df.Domain.nunique(), split=[len(f) for f in frames],
                      overlap=overlap, L=int(np.ceil(train.URL.str.len().quantile(.95)))))
    best, trials = fit_text(train, val, [.1,1,10])
    joblib.dump(best, models/"url.joblib", compress=3)
    _, check = fit_text(train,val,[max(trials,key=trials.get)],True)
    save("baseline",dict(raw=trials, normalized=check, threshold=best[2]))

