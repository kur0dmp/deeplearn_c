from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd


def counts(labels):
    return {key: int(value) for key, value in Counter(labels).items()}


def load_and_audit(root):
    paths = sorted(root.glob("*.csv"), key=lambda p: p.name.lower())
    assert len(paths) == 8, "Select the supplied MachineLearningCVE directory."
    groups = {
        "Train": [p for p in paths if not p.name.startswith(("Tuesday", "Thursday"))],
        "Validation": [p for p in paths if p.name.startswith("Tuesday")],
        "Test": [p for p in paths if p.name.startswith("Thursday")],
    }
    assert len(set().union(*groups.values())) == sum(map(len, groups.values()))
    raw_counts, raw_hashes = {}, []
    pool = {}
    invalid = {"NaN": Counter(), "+Inf": Counter(), "-Inf": Counter()}
    excluded = {"Destination Port", "Fwd Header Length.1"}
    values_by_column = None
    for split, files in groups.items():
        features, labels, keys, provenance = [], [], [], []
        for path in files:
            print("Auditing", path.name, flush=True)
            source_row = 2
            capture_counts = Counter()
            for frame in pd.read_csv(path, encoding="cp1252", chunksize=50000,
                                     float_precision="round_trip"):
                frame.columns = frame.columns.str.strip()

                seen_names = Counter()
                names = []
                for name in frame.columns:
                    seen_names[name] += 1
                    names.append(name if seen_names[name] == 1 else f"{name}.{seen_names[name]-1}")
                frame.columns = names
                label = frame.pop("Label").map(lambda s: re.sub(r"[^a-zA-Z0-9]+", " ", s).strip())
                capture_counts.update(label)
                numeric = frame.apply(pd.to_numeric, errors="raise").astype("float64")
                raw_hash = pd.util.hash_pandas_object(numeric.assign(Label=label), index=False)
                raw_hashes.append(raw_hash.to_numpy())
                for category, mask in (("NaN", numeric.isna()), ("+Inf", numeric.eq(np.inf)),
                                       ("-Inf", numeric.eq(-np.inf))):
                    invalid[category].update({col: int(n) for col, n in mask.sum().items() if n})
                if values_by_column is None:
                    values_by_column = {col: Counter() for col in numeric.columns}


                possible = numeric.mode(dropna=True).iloc[0]
                for col, value in possible.items():
                    if pd.notna(value):
                        values_by_column[col][float(value)] += 1
                features.append(numeric.to_numpy(dtype=np.float64))
                labels.extend(label)
                model_input = numeric.drop(columns=list(excluded), errors="ignore")

                model_input = model_input.astype("float64").replace([np.inf, -np.inf], np.nan)
                model_input = model_input.mask(model_input.eq(0), 0.0)
                keys.append(pd.util.hash_pandas_object(model_input, index=False).to_numpy())
                provenance.extend((path.name, row) for row in range(source_row, source_row + len(frame)))
                source_row += len(frame)
            raw_counts[path.name] = dict(capture_counts)
        x = np.concatenate(features)
        pool[split] = (x, np.array(labels), np.concatenate(keys), provenance)
    columns = list(values_by_column)
    rows = sum(map(len, raw_hashes))
    constant, near = [], {}
    for j, (col, candidates) in enumerate(values_by_column.items()):
        for value, _ in candidates.most_common():
            match = sum(np.count_nonzero(x[:, j] == value) for x, *_ in pool.values())
            if match == rows:
                constant.append(col)
                break
            if match >= 0.99 * rows:
                near[col] = match
                break
    audit = {
        "shape": [rows, len(columns) + 1], "raw_captures": raw_counts,
        "raw_labels": counts(label for _, labels, *_ in pool.values() for label in labels),
        "invalid": {kind: dict(value) for kind, value in invalid.items()},
        "constant": constant, "near_constant": near,
        "raw_duplicate_rows": rows - len(np.unique(np.concatenate(raw_hashes))),
        "capture_groups": {split: [p.name for p in items] for split, items in groups.items()},
        "raw_splits": {split: counts(labels) for split, (_, labels, _, _) in pool.items()},
    }
    return pool, columns, excluded, audit


def prepare(root, training_budget):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    pool, columns, excluded, audit = load_and_audit(root)
    train = pool["Train"][0]
    def is_constant(col):
        finite = col[np.isfinite(col)]
        return not len(finite) or finite.min() == finite.max()
    train_constant = [col for j, col in enumerate(columns) if is_constant(train[:, j])]
    keep_cols = [j for j, col in enumerate(columns) if col not in excluded.union(train_constant)]
    used_keys = np.array([], dtype=np.uint64)
    data = {}
    audit["dedup"] = {}
    audit["clean_splits"] = {}
    audit["feature_shift"] = {}
    rate_index = columns.index("Flow Packets/s")
    for split, (x, labels, keys, provenance) in pool.items():
        model_input = pd.DataFrame(x[:, keep_cols]).replace([np.inf, -np.inf], np.nan)
        model_input = model_input.mask(model_input.eq(0), 0.0)
        keys = pd.util.hash_pandas_object(model_input, index=False).to_numpy()
        del model_input


        inverse = pd.DataFrame({"key": keys, "label": labels})
        ambiguous = inverse.groupby("key", sort=False).label.nunique()
        ambiguous = ambiguous.index[ambiguous.gt(1)].to_numpy(dtype=np.uint64)
        _, first = np.unique(keys, return_index=True)
        first.sort()
        unambiguous = first[~np.isin(keys[first], ambiguous)]
        keep = unambiguous[~np.isin(keys[unambiguous], used_keys)]
        used_keys = np.union1d(used_keys, keys[keep])
        audit["dedup"][split] = {
            "within": len(x)-len(first), "ambiguous_unique": len(first)-len(unambiguous),
            "cross": len(unambiguous)-len(keep),
        }
        audit["clean_splits"][split] = counts(labels[keep])
        if split == "Train" and len(keep) > training_budget:
            rng = np.random.default_rng(17)
            classes = labels[keep]
            sampled = []
            for label, n in counts(classes).items():
                cap = min(n, max(1, int(round(training_budget*n/len(keep)))))
                sampled.append(rng.choice(keep[classes == label], cap, replace=False))
            keep = np.sort(np.concatenate(sampled))
        matrix = x[keep]
        matrix[~np.isfinite(matrix)] = np.nan
        data[split] = {"raw": matrix, "y": (labels[keep] != "BENIGN").astype(int),
                       "label": labels[keep], "key": keys[keep],
                       "where": [provenance[i] for i in keep], "rate": matrix[:, rate_index]}
        for feat in ("Flow Duration", "Total Fwd Packets", "Flow Packets/s"):
            col = matrix[:, columns.index(feat)]
            audit["feature_shift"].setdefault(split, {})[feat] = {
                str(group): np.nanquantile(col[data[split]["y"] == group], [.5, .9]).tolist()
                for group in (0, 1)}
    audit["overlap"] = {f"{a}/{b}": len(np.intersect1d(data[a]["key"], data[b]["key"]))
                        for a,b in (("Train","Validation"),("Train","Test"),("Validation","Test"))}
    assert not any(audit["overlap"].values())
    train = data["Train"]["raw"]


    audit.update({"retained": [columns[j] for j in keep_cols],
                  "dropped": sorted(excluded.union(train_constant)),
                  "train_constant": train_constant, "fit_labels": counts(data["Train"]["label"])})
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    scaler.fit(imputer.fit_transform(train[:, keep_cols]))
    for item in data.values():
        item["x"] = scaler.transform(imputer.transform(item["raw"][:, keep_cols])).astype("float32")
    audit["rate_cut"] = float(np.nanquantile(data["Train"]["rate"], .90))
    return data, columns, audit
