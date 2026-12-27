from zipfile import ZipFile
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from baseline import models, data, save, results, cutoff, measure
from predict import scores, encode
from train import train

def load_logs():
    with ZipFile(data/"logs.zip") as z:
        traces = pd.read_csv(z.open("preprocessed/Event_traces.csv"),usecols=["BlockId","Features"])
        labels = pd.read_csv(z.open("preprocessed/anomaly_label.csv"))
        templates = pd.read_csv(z.open("preprocessed/HDFS.log_templates.csv"))
    df = traces.merge(labels,on="BlockId",validate="one_to_one")
    df["y"] = (df.Label=="Anomaly").astype(int)
    sample, _ = train_test_split(df, train_size=150000, stratify=df.y, random_state=42)
    sample = sample.copy()
    sample["events"] = sample.Features.str.strip("[]").str.replace(","," ",regex=False)
    train_set, rest = train_test_split(sample,test_size=.30,stratify=sample.y,random_state=42)
    val, test = train_test_split(rest,test_size=.5,stratify=rest.y,random_state=42)
    assert len(set(train_set.BlockId) | set(val.BlockId) | set(test.BlockId)) == 150000
    return [train_set,val,test], dict(zip(templates.EventId,templates.EventTemplate))

def log_run():
    parts, templates = load_logs()
    rows = [part.events.str.split().tolist() for part in parts]
    labels = [part.y.to_numpy() for part in parts]
    lengths = np.array([len(row) for group in rows for row in group])
    length = int(np.ceil(np.quantile(list(map(len,rows[0])),.95)))
    unseen = ~parts[2].events.isin(parts[0].events).to_numpy()
    stats = dict(split=[len(p) for p in parts], positives=[int(y.sum()) for y in labels],
                 lengths=np.quantile(lengths,[.5,.95,1]).tolist(),length=length,
                 ids=len(set(t for group in rows for row in group for t in row)),
                 seen=int((~unseen).sum()),unseen=int(unseen.sum()),
                 unseen_anomalies=int(labels[2][unseen].sum()))
    print(stats,flush=True)
    save("logs",stats)
    vector = CountVectorizer(lowercase=False)
    x = vector.fit_transform(parts[0].events)
    baseline = LogisticRegression(class_weight="balanced",max_iter=1000,random_state=42).fit(x,labels[0])
    t = cutoff(labels[1],baseline.predict_proba(vector.transform(parts[1].events))[:,1])
    joblib.dump((vector,baseline,t),models/"events.joblib",compress=3)
    net, prob, threshold, vocab = train("events",rows,labels,length)
    base = baseline.predict_proba(vector.transform(parts[2].events))[:,1]
    y = labels[2]
    summary = {}
    for name, pred, limit in [("Counts",base,t),("GRU",prob,threshold)]:
        summary[name] = dict(all=measure(y,pred,limit),unseen=measure(y[unseen],pred[unseen],limit))
    rng = np.random.default_rng(42)
    shuffled = [rng.permutation(row[:length]).tolist() for row in rows[2]]
    summary["shuffle"] = float(average_precision_score(y,scores(net,encode(shuffled,vocab,length))))
    full = [rng.permutation(row).tolist() for row in rows[2]]
    summary["shuffle_full"] = float(average_precision_score(y,scores(net,encode(full,vocab,length))))
    save("log_test",summary)
    examples = []
    for detected, count in [(True,2),(False,1)]:
        indices = np.flatnonzero((y==1) & ((prob>=threshold)==detected))
        used = set()
        for i in sorted(indices, key=lambda i: len(rows[2][i]) if not detected else 0):
            events = rows[2][i]
            if tuple(events) in used or (detected and len(events)>length):
                continue
            used.add(tuple(events))
            examples.append(dict(block=parts[2].BlockId.iloc[i],events=events,score=float(prob[i]),
                                 detected=detected,templates={e:templates[e] for e in dict.fromkeys(events)}))
            if len(used)==count:
                break
    save("examples",examples)
    parts[2].sample(20,random_state=42)[["BlockId","events"]].to_csv(results/"blocks.csv",index=False)

if __name__=="__main__":
    log_run()

