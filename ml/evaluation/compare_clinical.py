"""Compare locally trained models on fixed Set A validation hours only."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as m

from ml.data.clinical_splits import load_splits, calculate_fingerprint
from ml.data.physionet_loader import PhysioNetDataset
from ml.preprocessing.pipeline import UnifiedPreprocessingPipeline
from ml.training.train_icu import load_clinical_model

SPLIT = "7b5a0fd2b4d491748eec918c16d99876e1fd1aa77d139864be17be155c5cb86e"
ROOT = Path("artifacts/models")
LR = ROOT / "clinical_baseline/full"
NN = ROOT / "clinical_lstm/full"
DATA = Path("data/raw/physionet2019")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def batches(rows):
    dataset = PhysioNetDataset(root_dir=str(DATA), source="A", max_patients=None)
    seen = set()
    batch = []
    for i in range(len(dataset)):
        record = dataset[i]
        key = str(record["patient_id"]).removeprefix("A_")
        if key not in rows.index:
            continue
        row = rows.loc[key]
        check(key not in seen, "Repeated validation patient")
        path = DATA / "training_setA" / (key + ".psv")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256,
              "Validation file changed")
        labels = np.asarray(record["labels"]).reshape(-1)
        check(len(labels) == row.observation_hours and labels.sum() == row.positive_hours
              and np.isin(labels, [0, 1]).all(), "Invalid label sequence")
        seen.add(key)
        batch.append(record)
        if len(batch) == 16:
            yield batch
            batch = []
    if batch:
        yield batch
    check(seen == set(rows.index), "Incomplete validation coverage")


def scores(y, p):
    check(p.shape == y.shape and np.all((p >= 0) & (p <= 1)), "Invalid scores")
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, p >= .5, labels=[0, 1]).ravel())
    return dict(auroc=m.roc_auc_score(y, p), average_precision=m.average_precision_score(y, p),
                accuracy=(tn+tp)/len(y), sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/max(1, tp+fp), f1=2*tp/(2*tp+fp+fn),
                balanced_accuracy=m.balanced_accuracy_score(y, p >= .5),
                brier=m.brier_score_loss(y, p), log_loss=m.log_loss(y, p),
                tp=tp, tn=tn, fp=fp, fn=fn)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    manifest = load_splits()
    check(calculate_fingerprint(manifest) == SPLIT, "Wrong manifest")
    rows = manifest.loc[manifest.split == "validation"].set_index("patient_id")
    check(len(rows) == 3050 and rows.index.is_unique and set(rows.source) == {"A"},
          "Wrong validation partition")
    report = json.loads((LR / "baseline_report.json").read_text(encoding="utf-8-sig"))
    net, _, ck = load_clinical_model(NN / "best_clinical_model.pt", device=torch.device("cpu"))
    net.eval()
    check(report["manifest_fingerprint"] == ck["fingerprint"] == SPLIT,
          "Checkpoint split mismatch")
    check(not report["development_run"] and not ck["development_run"] and ck["epoch"] == 5,
          "Expected full baseline and epoch 5 LSTM")
    # Only load the trusted joblib produced by this project's local training run.
    saved = joblib.load(LR / "logistic_regression.joblib")
    lr = saved["model"]
    check(list(lr.classes_) == [0, 1], "Unexpected baseline class order")
    pipes = [UnifiedPreprocessingPipeline.load(root / "preprocessing") for root in (LR, NN)]
    for pipe, meta in zip(pipes, [saved, ck]):
        names = list(pipe.get_clinical_feature_names())
        check(len(names) == 116 and names == list(meta["feature_names"]), "Feature mismatch")
    print("Both saved models and preprocessors loaded")
    parts = []
    count = 0
    for records in batches(rows):
        a, b = [pipe.prepare_clinical_batch(records) for pipe in pipes]
        y = np.concatenate([np.asarray(r["labels"]).reshape(-1) for r in records])
        for batch in (a, b):
            x, mask = batch["features"], batch["valid_mask"]
            lengths = [len(r["features"]) for r in records]
            expected = torch.arange(x.size(1))[None, :] < torch.tensor(lengths)[:, None]
            check(mask.dtype == torch.bool and torch.equal(mask, expected)
                  and batch["lengths"].tolist() == lengths, "Padding mismatch")
            check(np.array_equal(batch["labels"][mask].numpy(), y), "Target misalignment")
            check(torch.isfinite(x[mask]).all(), "Nonfinite inputs")
        p = lr.predict_proba(a["features"][a["valid_mask"]].numpy())[:, 1]
        q = net(b["features"], b["lengths"])[b["valid_mask"]].sigmoid().numpy()
        parts.append((y, p, q))
        count += len(records)
        if count % 400 == 0 or count == len(rows):
            print(f"Validation patients {count}/{len(rows)}", flush=True)
    y, p, q = [np.concatenate(z).astype(float) for z in zip(*parts)]
    check(len(y) == 118499 and y.sum() == 2563, "Unexpected validation hours")
    results = {"Logistic regression": scores(y, p), "LSTM": scores(y, q)}
    table = pd.DataFrame(results)
    print(table.to_string())
    for name, reference in zip(results, [report["validation_metrics"], ck["metrics"]]):
        for key in ("auroc", "average_precision"):
            expected = reference["ap" if name == "LSTM" and key == "average_precision" else key]
            check(abs(results[name][key] - expected) < 1e-5, f"{name} {key} differs from training")
    out = Path("artifacts/metrics/clinical_validation") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    table.to_csv(out / "metrics.csv", index_label="metric")
    summary = dict(split="Set A validation", fingerprint=SPLIT, patients=count,
                   hours=len(y), positive_hours=int(y.sum()), threshold=.5,
                   calibrated=False, lstm_epoch=ck["epoch"], metrics=results)
    path = out / "report.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    check(json.loads(path.read_text()) == summary, "Report readback failed")
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for name, prob in zip(results, [p, q]):
        f, t, _ = m.roc_curve(y, prob)
        precision, recall, _ = m.precision_recall_curve(y, prob)
        roc.plot(f, t, label=f"{name}  AUROC {results[name]['auroc']:.4f}")
        pr.step(recall, precision, where="post", label=f"{name}  AP {results[name]['average_precision']:.4f}")
    roc.plot([0, 1], [0, 1], "--", color="gray")
    pr.axhline(y.mean(), ls="--", color="gray", label=f"Prevalence {y.mean():.2%}")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision and recall")
    for ax in (roc, pr):
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle("Set A validation | 3,050 patients | 118,499 hours")
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    print("Saved:", out)
    print("VALIDATION COMPARISON PASSED")


if __name__ == "__main__":
    main()
