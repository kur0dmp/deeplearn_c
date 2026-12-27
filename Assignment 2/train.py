import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from baseline import urls, save, models, results, joblib, cutoff, measure
from predict import URLNet, LogNet, encode, scores

def train(key, rows, labels, length):
    torch.manual_seed(42)
    tokens = sorted(set(token for row in rows[0] for token in row))
    vocab = {token:i+2 for i, token in enumerate(tokens)}
    x, val, test = [encode(part,vocab,length) for part in rows]
    y = torch.tensor(labels[0],dtype=torch.float32)
    net = (URLNet if key == "url" else LogNet)(len(vocab)+2)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(len(y)-y.sum())/y.sum())
    optimizer = torch.optim.Adam(net.parameters(),lr=.001)
    best = -1
    history = []
    for epoch in range(1,11):
        net.train()
        total = 0
        for ids in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            loss = loss_fn(net(x[ids]),y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        ap = float(average_precision_score(labels[1], scores(net,val)))
        history.append([epoch,total/len(y),ap])
        print(key,history[-1],flush=True)
        if ap > best:
            best, best_epoch = ap, epoch
            weights = copy.deepcopy(net.state_dict())
        if epoch-best_epoch >= 2:
            break
    net.load_state_dict(weights)
    threshold = cutoff(labels[1],scores(net,val))
    torch.save(dict(vocab=vocab,length=length,weights=weights,threshold=threshold),models/(key+".pt"))
    info = dict(params=sum(p.numel() for p in net.parameters()),vocab=len(vocab)+2,
                length=length,best_epoch=best_epoch,history=history,threshold=threshold,
                positive_weight=float(loss_fn.pos_weight))
    save(key+"_training", info)
    epochs, losses, aps = np.array(history).T
    fig, axes = plt.subplots(1,2,figsize=(7,2.6),layout="constrained")
    for axis, values, title in zip(axes,[losses,aps],["Training loss","Validation AP"]):
        axis.plot(epochs,values,"o-",color="#155c77")
        axis.set(xlabel="Epoch",ylabel=title,xticks=epochs)
        axis.ticklabel_format(useOffset=False,axis="y")
    fig.savefig(results/(key+"_curve.png"),dpi=130)
    return net, scores(net,test), threshold, vocab

def url_run():
    frames = urls()
    rows = [f.URL.tolist() for f in frames]
    labels = [f.y.to_numpy() for f in frames]
    length = int(np.ceil(frames[0].URL.str.len().quantile(.95)))
    net, prob, t, _ = train("url",rows,labels,length)
    vector, baseline, b = joblib.load(models/"url.joblib")
    base = baseline.predict_proba(vector.transform(rows[2]))[:,1]
    save("url_test",dict(CNN=measure(labels[2],prob,t),TFIDF=measure(labels[2],base,b)))

if __name__ == "__main__":
    url_run()

