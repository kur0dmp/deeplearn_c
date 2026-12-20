import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import platform
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from audit import prepare

SEEDS = (42, 1024, 2026)
THRESHOLDS = np.unique(np.r_[np.linspace(0, 1, 2001), 1.00001])


def threshold(y, score, fpr_limit):

    positive = np.sort(score[y == 1])
    negative = np.sort(score[y == 0])
    tp = len(positive) - np.searchsorted(positive, THRESHOLDS)
    fp = len(negative) - np.searchsorted(negative, THRESHOLDS)
    f1 = 2 * tp / (len(positive) + tp + fp)
    acceptable = np.flatnonzero(fp / len(negative) <= fpr_limit)
    best = max(acceptable, key=lambda i: (f1[i], tp[i], -fp[i], THRESHOLDS[i]))
    return float(THRESHOLDS[best])


def operating_point(y, score, cutoff):
    tn, fp, fn, tp = confusion_matrix(y, score >= cutoff, labels=[0, 1]).ravel()
    return {
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)),
        "fpr": float(fp / (fp + tn)),
        "true_positives": int(tp),
        "false_positives": int(fp),
    }


def compare_cutoffs(validation_y, validation_scores, test_y, test_scores, sql):
    policies = {
        "1% cap": threshold(validation_y, validation_scores, .01),
        "2% cap": threshold(validation_y, validation_scores, .02),
        "5% cap": threshold(validation_y, validation_scores, .05),
        "Fixed 0.5": .5,
        "Uncapped F1": threshold(validation_y, validation_scores, 1.0),
    }
    return {
        policy: {
            "cutoff": cutoff,
            "validation": operating_point(validation_y, validation_scores, cutoff),
            "test": operating_point(test_y, test_scores, cutoff),
            "sql_alerts": int(np.count_nonzero(test_scores[sql] >= cutoff)),
        }
        for policy, cutoff in policies.items()
    }


def metrics(y, score, cutoff):
    pred = score >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AP": float(average_precision_score(y, score)),
            "Precision": float(precision_score(y, pred, zero_division=0)),
            "Recall": float(recall_score(y, pred, zero_division=0)),
            "Macro F1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "Weighted F1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "FPR": float(fp / (fp + tn)),
            "matrix": [int(v) for v in (tn, fp, fn, tp)]}


def train_mlp(train, val, config, seed, weighted=True):
    import torch
    from torch import nn

    class ResidualMLP(nn.Module):

        def __init__(self, features):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(features, 48), nn.LayerNorm(48), nn.GELU())
            self.block = nn.Sequential(nn.Linear(48, 48), nn.LayerNorm(48),
                                       nn.GELU(), nn.Dropout(.15), nn.Linear(48, 48))
            self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 1))

        def forward(self, x):
            z = self.stem(x)
            return self.head(z + self.block(z)).squeeze(-1)

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    net = ResidualMLP(train["x"].shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=config[0], weight_decay=config[1])
    x, y = torch.from_numpy(train["x"]), torch.as_tensor(train["y"], dtype=torch.float32)
    ratio = (len(y)-y.sum().item()) / y.sum().item()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio if weighted else 1.0))

    def predict(features):
        net.eval()
        with torch.inference_mode():
            parts = (net(batch).sigmoid().numpy()
                     for batch in torch.from_numpy(features).split(8192))
            return np.concatenate(list(parts))

    best_ap, best_state, best_epoch = -1, None, 0
    history = []
    start = perf_counter()
    for epoch in range(1, 13):
        net.train()
        total = 0.0
        for ids in torch.randperm(len(y)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        ap = average_precision_score(val["y"], predict(val["x"]))
        history.append([epoch, total/len(y), float(ap)])
        if ap > best_ap + 1e-5:
            best_ap, best_epoch = float(ap), epoch
            best_state = copy.deepcopy(net.state_dict())
        if epoch-best_epoch == 3:
            break
    net.load_state_dict(best_state)
    return predict, perf_counter()-start, {
        "config": list(config), "history": history, "best_epoch": best_epoch,
        "params": sum(p.numel() for p in net.parameters()), "pos_weight": ratio if weighted else 1.0,
        "selection_ap": best_ap,
    }


def benchmark(data, columns, audit, out):
    import torch
    import sklearn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train, val, test = (data[s] for s in ("Train", "Validation", "Test"))
    shifted = test["rate"] >= audit["rate_cut"]
    sql = test["label"] == "Web Attack Sql Injection"
    labels = sorted(set(test["label"]))
    trials, models, scores, decisions = {}, {}, {}, {}
    sensitivity = {}

    def evaluate(name, predict, duration, extra):
        validation_scores = predict(val["x"])
        score = predict(test["x"])
        comparison = compare_cutoffs(val["y"], validation_scores, test["y"], score, sql)
        sensitivity[name] = comparison
        cutoff = comparison["1% cap"]["cutoff"]
        validation = metrics(val["y"], validation_scores, cutoff)
        pred = score >= cutoff
        sample = test["x"][np.random.default_rng(903).choice(len(score), 1000, replace=False)]
        predict(sample)
        latencies = []
        for _ in range(12):
            start = perf_counter()
            predict(sample)
            latencies.append((perf_counter()-start)*1000)
        models[name] = dict(extra, train_s=duration, latency_ms=float(np.median(latencies)),
                            cutoff=cutoff, validation=validation,
                            test=metrics(test["y"], score, cutoff),
                            shifted=metrics(test["y"][shifted], score[shifted], cutoff),
                            subgroup={lab: [int(pred[test["label"] == lab].sum()),
                                            int((test["label"] == lab).sum())] for lab in labels})
        scores[name] = score
        decisions[name] = pred

    weights = compute_sample_weight("balanced", train["y"])
    choices = {
        "Logistic Regression": [(str(c), LogisticRegression(C=c, class_weight="balanced",
                                                             max_iter=400, random_state=42))
                                for c in (.05, .5, 5)],
        "Histogram Boosting": [(f"depth={depth}, leaf={leaf}", HistGradientBoostingClassifier(
            max_depth=depth, min_samples_leaf=leaf, max_iter=120, learning_rate=.1,
            early_stopping=False, random_state=42)) for depth, leaf in ((3, 64), (5, 32), (7, 20))],
    }
    for name, candidates in choices.items():
        trials[name], fitted = [], []
        for config, estimator in candidates:
            start = perf_counter()
            if name == "Histogram Boosting":
                estimator.fit(train["x"], train["y"], sample_weight=weights)
            else:
                estimator.fit(train["x"], train["y"])
            duration = perf_counter()-start
            ap = float(average_precision_score(val["y"], estimator.predict_proba(val["x"])[:, 1]))
            trials[name].append([config, ap, duration])
            fitted.append((ap, config, estimator, duration))
            print(name, config, ap, flush=True)
        _, config, estimator, duration = max(fitted, key=lambda row: row[0])
        evaluate(name, lambda x: estimator.predict_proba(x)[:, 1], duration, {"config": config})

    candidates = [(0.001, 0.0001), (0.0004, 0.001), (0.002, 0.01)]
    fitted, trials["MLP"] = [], []
    for config in candidates:
        result = train_mlp(train, val, config, SEEDS[0])
        trials["MLP"].append([list(config), result[2]["selection_ap"], result[1]])
        fitted.append((config, result))
        print("MLP", config, result[2]["selection_ap"], flush=True)
    config, best = max(fitted, key=lambda row: row[1][2]["selection_ap"])
    evaluate(f"MLP {SEEDS[0]}", *best)
    for seed in SEEDS[1:]:
        evaluate(f"MLP {seed}", *train_mlp(train, val, config, seed))
    evaluate("MLP unweighted 42", *train_mlp(train, val, config, SEEDS[0], weighted=False))

    representative = "MLP 42"
    tree = "Histogram Boosting"
    mlp_pred = decisions[representative]
    conditions = [
        ("Missed SQL injection", sql & ~mlp_pred),
        ("High-rate benign false alarm", (test["y"] == 0) & shifted & mlp_pred),
        ("MLP and tree disagree on a true attack", (test["y"] == 1) & (mlp_pred != decisions[tree])),
        ("MLP and tree disagree on a benign flow", (test["y"] == 0) & (mlp_pred != decisions[tree])),
        ("Other missed attack", (test["y"] == 1) & ~mlp_pred),
    ]
    error_cases, used = [], set()
    fields = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Packets/s",
              "Total Length of Fwd Packets", "Total Length of Bwd Packets"]
    for kind, mask in conditions:
        index = next((int(i) for i in np.flatnonzero(mask) if i not in used), None)
        if index is None:
            continue
        used.add(index)
        error_cases.append({"type": kind, "file": test["where"][index][0],
                            "row": test["where"][index][1], "label": test["label"][index],
                            "features": {f: float(test["raw"][index, columns.index(f)]) for f in fields},
                            "score": {name: float(scores[name][index]) for name in
                                      (representative, tree, "Logistic Regression")},
                            "pred": {name: bool(decisions[name][index]) for name in
                                     (representative, tree, "Logistic Regression")}})
    result = {"audit": audit, "models": models, "trials": trials, "errors": error_cases,
              "sensitivity": sensitivity,
              "shifted_counts": {lab: int((shifted & (test["label"] == lab)).sum()) for lab in labels},
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "cpu": platform.processor(), "logical_cpu": os.cpu_count(),
                              "pandas": pd.__version__, "numpy": np.__version__,
                              "sklearn": sklearn.__version__, "torch": torch.__version__,
                              "matplotlib": matplotlib.__version__}}
    out.mkdir(parents=True, exist_ok=True)
    def serialize_numpy(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported JSON value {type(value)}")

    (out/"results.json").write_text(json.dumps(result, indent=2, default=serialize_numpy),
                                    encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    palette = ("#204565", "#b35b38", "#368075")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), layout="constrained")
    for seed, color in zip(SEEDS, palette):
        curve = np.array(models[f"MLP {seed}"]["history"])
        axes[0].plot(curve[:,0], curve[:,1], ".-", color=color, label=f"Seed {seed}")
        axes[1].plot(curve[:,0], curve[:,2], ".-", color=color)
    axes[0].set(xlabel="Epoch", ylabel="Weighted training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation average precision")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out/"learning.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    for name, color in zip(("Logistic Regression", tree, representative), palette):
        precision, recall, _ = precision_recall_curve(test["y"], scores[name])
        ax.step(recall, precision, where="post", color=color, label=f"{name} (AP {models[name]['test']['AP']:.3f})")
    ax.axhline(test["y"].mean(), color="#777777", linestyle=":", label="Test prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1), ylim=(0,1.02))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out/"precision_recall.png", dpi=190)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Dataset root or MachineLearningCVE folder")
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--training-budget", type=int, default=100000)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cache", type=Path, help="Optional trusted local prepared-data cache")
    args = parser.parse_args()
    folder = args.data/"MachineLearningCVE" if (args.data/"MachineLearningCVE").is_dir() else args.data
    with threadpool_limits(limits=2):
        if args.cache and args.cache.is_file():
            with args.cache.open("rb") as handle:
                data, columns, audit = pickle.load(handle)
        else:
            data, columns, audit = prepare(folder, args.training_budget)
            if args.cache:
                with args.cache.open("wb") as handle:
                    pickle.dump((data, columns, audit), handle, protocol=5)
        if not args.prepare_only:
            benchmark(data, columns, audit, args.out)


if __name__ == "__main__":
    main()
