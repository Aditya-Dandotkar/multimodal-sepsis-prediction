"""Fit a logistic recalibration on Set A calibration patients only."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score

from ml.evaluation.compare_clinical import NN, SPLIT, batches, check
from ml.evaluation.calibration import ProbabilityCalibrator
from ml.data.clinical_splits import load_splits, calculate_fingerprint
from ml.preprocessing.pipeline import UnifiedPreprocessingPipeline
from ml.training.train_icu import load_clinical_model


@torch.no_grad()
def collect(net, pipe, manifest, split, counts):
    rows = manifest.loc[manifest.split == split].set_index("patient_id")
    check(len(rows) == counts[0] and rows.index.is_unique, "Partition size mismatch")
    print("Scoring", split, flush=True)
    parts = []
    seen = 0
    for records in batches(rows):
        batch = pipe.prepare_clinical_batch(records)
        x, lengths = batch["features"], batch["lengths"]
        mask = batch["valid_mask"]
        check(lengths.tolist() == [len(r["features"]) for r in records], "Lengths changed")
        valid = torch.arange(x.size(1))[None, :] < lengths[:, None]
        check(mask.dtype == torch.bool and torch.equal(mask, valid), "Incorrect padding")
        y = np.concatenate([np.asarray(r["labels"]).reshape(-1) for r in records])
        check(np.array_equal(batch["labels"][mask].numpy(), y), "Label mismatch")
        z = net(x, lengths)[mask].numpy().astype(float)
        check(z.shape == y.shape and np.isfinite(z).all(), "Invalid logits")
        parts.append((z, y))
        seen += len(records)
        if seen % 400 == 0 or seen == len(rows):
            print(f"{split} patients {seen}/{len(rows)}", flush=True)
    z, y = [np.concatenate(col) for col in zip(*parts)]
    check((seen, len(y), int(y.sum())) == counts, "Hourly coverage mismatch")
    print("Hours", len(y), "Positive", int(y.sum()))
    return z, y.astype(int)


def evaluate(y, p):
    check(p.shape == y.shape and np.all((p >= 0) & (p <= 1)), "Invalid probabilities")
    frame = pd.DataFrame(dict(score=p, label=y, bin=np.minimum((p * 10).astype(int), 9)))
    bins = frame.groupby("bin").agg(hours=("label", "size"), predicted=("score", "mean"),
                                    observed=("label", "mean")).reset_index()
    error = np.average(abs(bins.predicted - bins.observed), weights=bins.hours)
    return dict(brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p)),
                ece10=float(error), mean_score=float(p.mean()), prevalence=float(y.mean()),
                auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p))), bins


def main():
    torch.set_num_threads(2)
    manifest = load_splits()
    check(calculate_fingerprint(manifest) == SPLIT and manifest.patient_id.is_unique
          and set(manifest.source) == {"A"}, "Unexpected patient manifest")
    path = NN / "best_clinical_model.pt"
    model, _, ck = load_clinical_model(path, device=torch.device("cpu"))
    model.eval()
    check(ck["fingerprint"] == SPLIT and not ck["development_run"] and ck["epoch"] == 5,
          "Expected verified full epoch 5 model")
    pipe = UnifiedPreprocessingPipeline.load(NN / "preprocessing")
    check(list(pipe.get_clinical_feature_names()) == list(ck["feature_names"]),
          "Preprocessing order mismatch")
    zc, yc = collect(model, pipe, manifest, "calibration", (3051, 119051, 2574))
    cal = ProbabilityCalibrator(method="logistic", n_bins=10)
    cal.fit(zc, yc)
    print("Logistic calibration fitted")
    z, y = collect(model, pipe, manifest, "validation", (3050, 118499, 2563))
    raw = expit(z)
    p = np.asarray(cal.predict_proba(z), dtype=float).reshape(-1)
    before, a = evaluate(y, raw)
    after, b = evaluate(y, p)
    print(pd.DataFrame({"raw": before, "calibrated": after}).to_string())
    for key in ("auroc", "ap"):
        check(abs(before[key] - ck["metrics"][key]) < 1e-5, "Validation score mismatch")
    ordered = p[np.argsort(z)]
    check(np.all(np.diff(ordered) >= -1e-10) and np.ptp(p) > 0, "Invalid calibration order")
    out = Path("artifacts/models/clinical_lstm/calibration") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    dest = out / "calibrator.json"
    cal.save(dest)
    restored = ProbabilityCalibrator.load(dest)
    np.testing.assert_allclose(np.asarray(restored.predict_proba(z)).reshape(-1), p,
                               rtol=1e-6, atol=1e-8)
    print("Calibrator restoration passed")
    summary = dict(method="logistic", fingerprint=SPLIT, epoch=5,
                   model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   fit="Set A calibration", evaluated="Set A validation",
                   raw=before, calibrated=after)
    report = out / "report.json"
    report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    check(json.loads(report.read_text()) == summary, "Report readback failed")
    pd.concat([a.assign(stage="raw"), b.assign(stage="calibrated")]).to_csv(
        out / "bins.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, title, table in zip(axes, ["Raw", "Calibrated"], [a, b]):
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.scatter(table.predicted, table.observed, s=20 + 180*np.sqrt(table.hours/len(y)))
        ax.set(title=title, xlabel="Mean predicted score", ylabel="Observed positive fraction",
               xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        ax.grid(alpha=.2)
    fig.suptitle("Set A validation | Hourly reliability | 10 equal-width bins")
    fig.savefig(out / "reliability.png", dpi=180)
    plt.close(fig)
    print("Saved:", out)
    print("CALIBRATION PIPELINE CHECKS PASSED")


if __name__ == "__main__":
    main()
