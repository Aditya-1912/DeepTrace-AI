import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn import metrics as sk

from .config import LABELS, STAGES
from .dataset import crop_image, loader
from .explainability import gradcam, visualize
from .models import build, counts
from .preprocessing import decode
from .utils import load_pt, save_json, save_pt


@torch.no_grad()
def predict(model, batches):
    model.eval()
    device = next(model.parameters()).device
    logits = []
    elapsed = 0.0
    for x, _ in batches:
        x = x.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        values = model(x).flatten().cpu().double().numpy()
        elapsed += perf_counter() - start
        logits.extend(values)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite prediction")
    return np.asarray(logits), elapsed * 1000 / len(logits)


def tune(y, z):
    def nll(t):
        return np.mean(np.logaddexp(0, z / t) - np.asarray(y) * z / t)

    t = float(minimize_scalar(nll, bounds=(0.25, 8), method="bounded").x)
    p = expit(z / t)
    fpr, tpr, thresholds = sk.roc_curve(y, p, drop_intermediate=False)
    allowed = (thresholds > 0) & (thresholds < 1)
    # Include 0.5 and break ties toward the central operating point.
    options = [(sk.balanced_accuracy_score(y, p >= 0.5), 0.0, 0.5)]
    options.extend(
        ((1 + b - a) / 2, -abs(c - 0.5), float(c))
        for a, b, c in zip(fpr[allowed], tpr[allowed], thresholds[allowed])
    )
    return t, max(options)[2]


def metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = map(int, sk.confusion_matrix(y, pred, labels=[0, 1]).ravel())
    both = len(np.unique(y)) == 2
    return dict(
        accuracy=sk.accuracy_score(y, pred),
        precision=sk.precision_score(y, pred, zero_division=0),
        recall=sk.recall_score(y, pred, zero_division=0),
        f1=sk.f1_score(y, pred, zero_division=0),
        specificity=tn / (tn + fp) if tn + fp else None,
        balanced_accuracy=sk.balanced_accuracy_score(y, pred) if both else None,
        roc_auc=sk.roc_auc_score(y, p) if both else None,
        average_precision=sk.average_precision_score(y, p) if both else None,
        fpr=fp / (fp + tn) if tn + fp else None,
        fnr=fn / (tp + fn) if tp + fn else None,
        brier=sk.brier_score_loss(y, p),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def table(frame, out, name):
    frame.to_csv(out / f"results/{name}.csv", index=False)
    save_json(out / f"results/{name}.json", frame.to_dict("records"))
    heading = (
        "Software fixtures only" if out.name.startswith("smoke") else name.replace("_", " ").title()
    )
    rows = [
        "| " + " | ".join(map(str, row)) + " |"
        for row in [frame.columns, ["---"] * len(frame.columns), *frame.round(5).values.tolist()]
    ]
    (out / f"results/{name}.md").write_text("# " + heading + "\n\n" + "\n".join(rows) + "\n")


def curves(y, p, t, name, out):
    pred = p >= t
    save_json(
        out / f"results/{name}_report.json",
        sk.classification_report(y, pred, target_names=LABELS, output_dict=True, zero_division=0),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    sk.ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=LABELS, ax=axes[0], colorbar=False, cmap="Blues"
    )
    sk.RocCurveDisplay.from_predictions(y, p, ax=axes[1])
    sk.PrecisionRecallDisplay.from_predictions(y, p, ax=axes[2])
    fig.suptitle(name + (" • software fixtures only" if out.name.startswith("smoke") else ""))
    fig.savefig(out / f"figures/{name}.png")
    plt.close(fig)


def compare(df, cfg, out, device):
    val = df[df.split == "val"]
    y = val.label.to_numpy()
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for stage, ax in zip(STAGES, axes):
        path = out / f"checkpoints/{stage}.best.pt"
        state = load_pt(path)
        if state["run"] != out.name or state["stage"] != stage:
            raise ValueError("Mismatched checkpoint")
        net = build(stage)
        net.load_state_dict(state["model"])
        net.eval().to(device)
        z, ms = predict(net, loader(val, cfg))
        temp, t = tune(y, z)
        scores = expit(z / temp)
        rows.append(
            dict(
                stage=stage,
                threshold=t,
                temperature=temp,
                ms_per_image=ms,
                model_mb=path.stat().st_size / 1e6,
                raw_brier=sk.brier_score_loss(y, expit(z)),
                **counts(net),
                **metrics(y, scores, t),
            )
        )
        curves(y, scores, t, f"val_{stage}", out)
        h = pd.DataFrame(json.loads((out / f"logs/{stage}.json").read_text()))
        ax.plot(h.epoch, h.train, "o-", label="Training")
        ax.plot(h.epoch, h.val, "o-", label="Validation")
        ax.set(title=stage, xlabel="Epoch", ylabel="BCE loss")
        ax.legend()
    fig.savefig(out / "figures/training.png")
    plt.close(fig)
    table(pd.DataFrame(rows), out, "validation")
    winner = max(rows, key=lambda row: (row["roc_auc"], row["balanced_accuracy"]))
    save_json(out / "results/selection.json", winner)
    state = load_pt(out / f"checkpoints/{winner['stage']}.best.pt")
    save_pt(
        out / "checkpoints/detector.pt",
        dict(
            **state,
            schema=1,
            positive=LABELS[1],
            temperature=winner["temperature"],
            threshold=winner["threshold"],
            margin=cfg["margin"],
            size=cfg["size"],
        ),
    )
    return pd.DataFrame(rows)


def final_test(detector, df, cfg, out):
    test = df[df.split == "test"].reset_index(drop=True)
    z, ms = predict(detector.model, loader(test, cfg))
    scores = expit(z / detector.temperature)
    y = test.label.to_numpy()
    result = dict(stage=detector.stage, ms_per_image=ms, **metrics(y, scores, detector.threshold))
    curves(y, scores, detector.threshold, "test", out)
    table(pd.DataFrame([result]), out, "test")
    test["score"] = scores
    test["pred"] = (scores >= detector.threshold).astype(int)
    test["outcome"] = [("TN", "FP", "FN", "TP")[2 * a + b] for a, b in zip(y, test.pred)]
    test["distance"] = abs(test.score - detector.threshold)
    test[["source", "label", "pred", "score", "outcome", "distance"]].to_csv(
        out / "results/predictions.csv", index=False
    )
    return test


def examples(detector, test, out):
    examples = {}
    for name in ("TP", "TN", "FP", "FN", "boundary"):
        subset = test if name == "boundary" else test[test.outcome == name]
        if subset.empty:
            continue
        row = subset.sort_values("distance", ascending=name == "boundary").iloc[0]
        crop = crop_image(row)
        cam = gradcam(detector.model, crop, int(row.pred), detector.size)
        heat, overlay = visualize(crop, cam)
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained")
        for ax, img, title in zip(
            axes,
            [decode(row.path), crop, heat, overlay],
            ["Input", "Crop", "Grad-CAM" if cam.any() else "Flat attribution", "Overlay"],
        ):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(
            f"{name} • {LABELS[row.pred]} • manipulation score {row.score:.3f}"
            if not out.name.startswith("smoke")
            else "Software fixtures only"
        )
        fig.savefig(out / f"figures/cam_{name}.png")
        plt.close(fig)
        examples[name] = dict(
            source=row.source, truth=int(row.label), score=row.score, flat=not bool(cam.any())
        )
    save_json(out / "results/explanations.json", examples)
    return examples


def error_analysis(test, out):
    grouped = test.assign(error=test.label.ne(test.pred)).groupby(
        ["category", "format", "face_count"], dropna=False
    )
    frame = grouped.agg(
        n=("error", "size"),
        error_rate=("error", "mean"),
        mean_bpp=("bpp", "mean"),
        mean_width=("width", "mean"),
    ).reset_index()
    table(frame, out, "errors")
    summary = {k: int((test.outcome == k).sum()) for k in ("TP", "TN", "FP", "FN")}
    summary["near_threshold"] = int((test.distance <= 0.1).sum())
    save_json(out / "results/error_counts.json", summary)
    return summary
