"""Five grouped folds for model selection, then one locked evaluation."""
import itertools
import json
import os
import shutil
import subprocess

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset import build, SEED
from palm import ROOT, DATA, LABELS, OUT, predict

EPOCHS = 35
BASE = "Logistic"
RAW = "Initial dense"
TUNED = "Tuned dense"
ALT = "Colour logistic"


def network(width, alpha):
    return MLPClassifier(hidden_layer_sizes=(width,), activation="relu", solver="adam",
                         alpha=alpha, learning_rate_init=.002, batch_size=64,
                         random_state=SEED, shuffle=False)


def stats(y, probs):
    guessed = probs.argmax(1)
    return dict(loss=log_loss(y, probs.astype(float) / probs.astype(float).sum(1, keepdims=True)),
                accuracy=(y == guessed).mean(), f1=f1_score(y, guessed, average="macro"))


def fit_net(x, y, train, val, config):
    """Fit the scaler only to each training partition. Capture true epoch losses."""
    enc, width, alpha = config
    scale = StandardScaler().fit(x[train])
    a = scale.transform(x[train])
    b = scale.transform(x[val])
    model = network(width, alpha)
    rng = np.random.default_rng(SEED)
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(train))
        model.partial_fit(a[order], y[train][order], classes=np.arange(3))
        train_metrics = stats(y[train], model.predict_proba(a))
        probs = model.predict_proba(b)
        yield dict(epoch=epoch, encoding=enc, units=width, alpha=alpha,
                   train_loss=train_metrics["loss"], train_accuracy=train_metrics["accuracy"],
                   **stats(y[val], probs)), probs.argmax(1)


def logistic(x, y, train):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10., max_iter=1500)
                         ).fit(x[train], y[train])


def select(frame, arrays):
    y = frame.y.to_numpy()
    configs = [(0, 64, 0.)] + list(itertools.product([0, 1], [32, 96], [.01, 1.]))
    rows, guesses = [], {}
    for fold in range(5):
        tr = np.flatnonzero((frame.fold >= 0) & (frame.fold != fold))
        val = np.flatnonzero(frame.fold == fold)
        for i, name in enumerate([BASE, ALT]):
            x = arrays[i]
            guesses[fold, name] = logistic(x, y, tr).predict(x[val])
        for cfg in configs:
            for metrics, pred in fit_net(arrays[cfg[0]], y, tr, val, cfg):
                rows.append(dict(fold=fold, **metrics))
                guesses[fold, cfg, metrics["epoch"]] = pred
    history = pd.DataFrame(rows)
    keys = ["encoding", "units", "alpha"]
    curves = history.groupby(keys + ["epoch"], as_index=False).mean(numeric_only=True)
    grid = curves.loc[curves.groupby(keys).loss.idxmin()].sort_values("f1", ascending=False)
    best = grid.loc[grid.alpha > 0].iloc[0]
    chosen = (int(best.encoding), int(best.units), float(best.alpha))
    stop = int(best.epoch)
    history.to_csv(OUT / "history.csv", index=False)
    grid.drop(columns="fold").to_csv(OUT / "search.csv", index=False)
    cv = []
    for fold in range(5):
        part = frame.loc[frame.fold == fold, ["id", "fold", "label"]].copy()
        for name, key in [(BASE, (fold, BASE)), (ALT, (fold, ALT)),
                          (RAW, (fold, configs[0], EPOCHS)), (TUNED, (fold, chosen, stop))]:
            cv.append(part.assign(model=name, predicted=np.array(LABELS)[guesses[key]]))
    pd.concat(cv).to_csv(OUT / "validation.csv", index=False)
    return chosen, stop


def final_network(x, y, train, cfg, epochs):
    scaler = StandardScaler().fit(x[train])
    values = scaler.transform(x[train])
    rng = np.random.default_rng(SEED)
    model = network(*cfg[1:])
    for _ in range(epochs):
        order = rng.permutation(len(train))
        model.partial_fit(values[order], y[train][order], classes=np.arange(3))
    return make_pipeline(scaler, model)


def evaluate(frame, arrays, thumbs, cfg, stop):
    tr, test = np.flatnonzero(frame.fold >= 0), np.flatnonzero(frame.fold < 0)
    y = frame.y.to_numpy()
    # Fit everything before examining the test predictions.
    models = {BASE: (0, logistic(arrays[0], y, tr)), ALT: (1, logistic(arrays[1], y, tr)),
              RAW: (0, final_network(arrays[0], y, tr, (0, 64, 0.), EPOCHS)),
              TUNED: (cfg[0], final_network(arrays[cfg[0]], y, tr, cfg, stop))}
    rows = []
    for name, (enc, pipe) in models.items():
        probs = pipe.predict_proba(arrays[enc][test])
        if name == TUNED:
            path = OUT / "network.joblib"
            joblib.dump(dict(pipeline=pipe, encoding=enc, labels=LABELS), path, compress=3)
            loaded = joblib.load(path)
            np.testing.assert_allclose(loaded["pipeline"].predict_proba(arrays[enc][test]), probs)
            np.testing.assert_allclose(predict(loaded, Image.fromarray(thumbs[test[0]])),
                                       probs[0], atol=1e-5)
        part = frame.iloc[test][["id", "fold", "label"]].copy()
        rows.append(part.assign(model=name, predicted=np.array(LABELS)[probs.argmax(1)],
                                confidence=probs.max(1)))
    pd.concat(rows).to_csv(OUT / "test.csv", index=False)
    (OUT / "settings.json").write_text(json.dumps(dict(encoding=cfg[0], units=cfg[1],
                                                  alpha=cfg[2], epoch=stop)))


def r_analysis(frame, pixels):
    local = ROOT / ".tools/R/bin/Rscript.exe"
    r = os.getenv("RSCRIPT") or (str(local) if local.exists() else shutil.which("Rscript"))
    if not r:
        raise RuntimeError("Install R and add Rscript to PATH or set RSCRIPT to its full path.")
    dev = frame.fold >= 0
    np.savetxt(DATA / "pixels.csv", pixels[dev], fmt="%.7f", delimiter=",")
    frame.loc[dev, ["id", "label", "brightness"]].to_csv(DATA / "dev.csv", index=False)
    env = os.environ.copy()
    if os.name == "nt":
        env.update(LANG="C", LC_ALL="C", LC_CTYPE="C")
    subprocess.run([r, "--vanilla", str(ROOT / "analysis.R")], cwd=ROOT, check=True, env=env)


def run(data):
    audit, frame, pixels, colour, thumbs = data
    with threadpool_limits(1):
        chosen, stop = select(frame, (pixels, colour))
        print("Selected encoding, width, L2 and epoch", *chosen, stop, flush=True)
        evaluate(frame, (pixels, colour), thumbs, chosen, stop)
    r_analysis(frame, pixels)
    print(pd.read_csv(OUT / "comparison.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    run(build())
