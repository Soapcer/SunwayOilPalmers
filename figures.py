"""Generate the exact same figures and photo examples for both deliverables."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from palm import LABELS, OUT

INK, GREEN, RUST = "#203932", "#006B58", "#BE4F23"
COLOURS = [GREEN, RUST, "#6253A6", "#926909"]


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def finish(fig, name):
    fig.tight_layout(pad=1.3)
    fig.savefig(OUT / f"{name}.png", dpi=135, bbox_inches="tight")
    plt.close(fig)


def photo_grid(thumbs, rows, names, title, filename):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(9, 2.15 * len(rows) + .5),
                             squeeze=False)
    fig.suptitle(title, weight="bold")
    for row, ids, name in zip(axes, rows, names):
        row[0].set_ylabel(name, weight="bold")
        for ax, i in zip(row, ids):
            ax.imshow(thumbs[i])
            ax.set(xticks=[], yticks=[], xlabel=f"Photo {i}")
    finish(fig, filename)


def explore(audit, frame, thumbs):
    dev = frame[frame.fold >= 0]
    ids = [dev.loc[dev.label == c, "id"].sample(6, random_state=1033).tolist() for c in LABELS]
    photo_grid(thumbs, [r[:4] for r in ids], LABELS, "Oil palm fruit bunches by label", "samples")
    counts = pd.DataFrame({"Original": audit.label.value_counts(), "Kept": frame.label.value_counts()
                           }).loc[list(LABELS)]
    counts.to_csv(OUT / "counts.csv")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    counts.plot.bar(ax=ax, rot=0, color=["#AACABD", GREEN], width=.68)
    for container in ax.containers:
        ax.bar_label(container)
    ax.set(title="Exact duplicates change the class balance", ylabel="Photos", xlabel="Ripeness",
           ylim=(0, counts.max().max() * 1.3))
    ax.legend(ncol=2, loc="upper center")
    finish(fig, "balance")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, colour, line in zip(LABELS, COLOURS, ["-", "--", ":"]):
        v = dev.loc[dev.label == name, "brightness"]
        ax.hist(v, bins=np.linspace(0, 1, 26), histtype="step", label=name, lw=2.2,
                color=colour, linestyle=line)
    ax.set(title="Brightness overlaps across labels", xlabel="Mean RGB intensity (0–1)",
           ylabel="Development photos")
    ax.legend()
    finish(fig, "brightness")
    return {name: row for name, row in zip(LABELS, ids)}


def diagnostics():
    settings = json.loads((OUT / "settings.json").read_text())
    hist = read("history")
    for key, cfg in [("before", dict(encoding=0, units=64, alpha=0)), ("after", settings)]:
        subset = hist[(hist.encoding == cfg["encoding"]) & (hist.units == cfg["units"]) &
                      (hist.alpha == cfg["alpha"])]
        mean = subset.groupby("epoch").mean()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, field, unit in zip(axes, ["loss", "accuracy"], ["Cross-entropy", "Accuracy"]):
            ax.plot(mean.index, mean["train_" + field], color=GREEN, lw=2.2, label="Training")
            ax.plot(mean.index, mean[field], "--", color=RUST, lw=2.2, label="Validation")
            if key == "after":
                ax.axvline(settings["epoch"], color=INK, ls=":", label="Selected epoch")
            ax.set(xlabel="Epoch", ylabel=unit, title=f"Mean {field} across five folds")
            ax.legend(fontsize=8)
        finish(fig, key)
    test = read("test")
    example_ids = set()
    for model, part in test.groupby("model"):
        matrix = pd.crosstab(part.label, part.predicted).reindex(index=LABELS, columns=LABELS,
                                                               fill_value=0)
        fig, ax = plt.subplots(figsize=(4.7, 4))
        ax.imshow(matrix, cmap="BuGn", vmin=0)
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set(xlabel="Predicted label", ylabel="Dataset label", title=f"{model} · test photos")
        for (i, j), n in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, str(n), ha="center", va="center", weight="bold", fontsize=14,
                    color="white" if n > .62 * matrix.to_numpy().max() else INK)
        finish(fig, model.replace(" ", "_"))
        example_ids.update(part[part.label != part.predicted].head(6).id)
    return example_ids


def structure(thumbs):
    p = read("pca")
    s = read("scree")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(s.pc, s.share * 100, color=GREEN)
    ax.set(xlabel="Principal component", ylabel="Variance explained (%)", xticks=s.pc,
           title="What each pixel component captures")
    finish(fig, "scree")
    for k in [2, 3, 4]:
        fig, ax = plt.subplots(figsize=(7, 4))
        rows, names = [], []
        for group, part in p.groupby(f"k{k}"):
            ax.scatter(part.PC1, part.PC2, color=COLOURS[group - 1], alpha=.58, s=16,
                       marker="os^D"[group - 1], label=f"Group {group}")
            rows.append(part.nsmallest(4, f"d{k}").id.tolist())
            names.append(f"Group {group}")
        ax.set(xlabel=f"PC1 ({s.share[0]:.1%})", ylabel=f"PC2 ({s.share[1]:.1%})",
               title=f"Development photos in {k} visual groups")
        ax.legend(fontsize=8)
        finish(fig, f"pca{k}")
        photo_grid(thumbs, rows, names, "Photos nearest each group centre", f"centres{k}")


def generate(data):
    audit, frame, _, _, thumbs = data
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.labelcolor": INK, "font.size": 10}):
        samples = explore(audit, frame, thumbs)
        examples = diagnostics()
        structure(thumbs)
    (OUT / "samples.json").write_text(json.dumps(samples))
    folder = OUT / "photos"
    folder.mkdir(exist_ok=True)
    for i in examples.union(*samples.values()):
        Image.fromarray(thumbs[i]).save(folder / f"{i}.png")


if __name__ == "__main__":
    from dataset import build
    generate(build())
