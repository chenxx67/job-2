import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score

SEEDS, RATES = [11, 23, 37], [0, 0.1, 0.2, 0.3]
METHODS = ["CE", "L2", "Dropout", "Smooth"]
EPOCHS, BATCH, LR = 50, 64, 0.001


def forward(x, p, mask=None):
    h = np.maximum(x @ p[0] + p[1], 0)
    used = h if mask is None else h * mask
    z = used @ p[2] + p[3]
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return h, used, e / e.sum(axis=1, keepdims=True)


def fit(x, noisy, xv, yv, seed, method):
    init, shuffle, dropout = [np.random.default_rng(seed + i) for i in [0, 1000, 2000]]
    p = [
        init.normal(0, np.sqrt(2 / 64), (64, 64)),
        np.zeros(64),
        init.normal(0, np.sqrt(2 / 64), (64, 10)),
        np.zeros(10),
    ]
    m, v = [[np.zeros_like(a) for a in p] for _ in range(2)]
    targets = np.eye(10)[noisy]
    if method == "Smooth":
        targets = 0.9 * targets + 0.01
    step, best_score, history = 0, (-1, -np.inf), []
    for epoch in range(1, EPOCHS + 1):
        order = shuffle.permutation(len(x))
        for start in range(0, len(x), BATCH):
            idx = order[start : start + BATCH]
            xb, target = x[idx], targets[idx]
            mask = (
                (dropout.random((len(idx), 64)) >= 0.25) / 0.75
                if method == "Dropout"
                else None
            )
            h, used, prob = forward(xb, p, mask)
            dz = (prob - target) / len(idx)
            dh = dz @ p[2].T
            if mask is not None:
                dh *= mask
            dh *= h > 0
            grad = [xb.T @ dh, dh.sum(0), used.T @ dz, dz.sum(0)]
            if method == "L2":
                grad[0] += 0.002 * p[0]
                grad[2] += 0.002 * p[2]
            step += 1
            for k in range(4):
                m[k] = 0.9 * m[k] + 0.1 * grad[k]
                v[k] = 0.999 * v[k] + 0.001 * grad[k] ** 2
                p[k] -= (
                    LR
                    * (m[k] / (1 - 0.9**step))
                    / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
                )
        prob = forward(xv, p)[2]
        acc = accuracy_score(yv, prob.argmax(1))
        loss = -np.log(np.clip(prob[np.arange(len(yv)), yv], 1e-12, 1)).mean()
        history.append((epoch, acc, loss))
        if (acc, -loss) > best_score:
            best_score, best, best_epoch = (acc, -loss), [a.copy() for a in p], epoch
    return best, best_epoch, best_score[0], history


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    data = load_digits()
    x = data.data / 16.0
    y = data.target
    ids = np.arange(len(y))
    train, hold = train_test_split(ids, test_size=0.4, stratify=y, random_state=2022)
    valid, test = train_test_split(
        hold, test_size=0.5, stratify=y[hold], random_state=2022
    )
    split = np.full(len(y), "test", dtype=object)
    split[train] = "train"
    split[valid] = "valid"
    pd.DataFrame({"sample_id": ids, "label": y, "split": split}).to_csv(
        out / "split.csv", index=False
    )
    rows, preds, histories, noises, recalls = [], [], [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 3000)
        order = rng.permutation(len(train))
        replacement = (y[train] + rng.integers(1, 10, len(train))) % 10
        for rate in RATES:
            noisy = y[train].copy()
            selected = order[: round(rate * len(train))]
            noisy[selected] = replacement[selected]
            noises.extend(
                (seed, rate, train[i], y[train[i]], noisy[i]) for i in selected
            )
            for method in METHODS:
                tick = time.perf_counter()
                p, ep, va, hist = fit(x[train], noisy, x[valid], y[valid], seed, method)
                prob = forward(x[test], p)[2]
                pred = prob.argmax(1)
                acc = accuracy_score(y[test], pred)
                f1 = f1_score(y[test], pred, average="macro")
                rows.append(
                    (
                        seed,
                        rate,
                        method,
                        len(selected),
                        ep,
                        va,
                        acc,
                        f1,
                        time.perf_counter() - tick,
                    )
                )
                preds.extend(
                    (seed, rate, method, sid, a, b, c)
                    for sid, a, b, c in zip(test, y[test], pred, prob.max(1))
                )
                recalls.extend(
                    (seed, rate, method, c, r)
                    for c, r in enumerate(
                        recall_score(y[test], pred, labels=np.arange(10), average=None)
                    )
                )
                histories.extend((seed, rate, method, *h) for h in hist)
                print(
                    f"{seed} {rate:.1f} {method:7s} epoch={ep} acc={acc:.4f} f1={f1:.4f}",
                    flush=True,
                )
    files = [
        (
            "runs",
            rows,
            "seed noise_rate method corrupted_n best_epoch val_accuracy accuracy macro_f1 seconds",
        ),
        (
            "predictions",
            preds,
            "seed noise_rate method sample_id actual predicted confidence",
        ),
        ("history", histories, "seed noise_rate method epoch val_accuracy val_ce"),
        ("noise_map", noises, "seed noise_rate sample_id actual corrupted"),
        ("recall", recalls, "seed noise_rate method class recall"),
    ]
    for name, values, cols in files:
        pd.DataFrame(values, columns=cols.split()).to_csv(
            out / f"{name}.csv", index=False
        )
    meta = {
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "split_seed": 2022,
        "seeds": SEEDS,
        "rates": RATES,
        "methods": METHODS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "parameters": 4810,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "seconds": sum(r[-1] for r in rows),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    run(parser.parse_args().out)
