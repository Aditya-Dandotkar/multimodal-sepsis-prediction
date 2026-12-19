"""Research-only hourly threshold selection on Set A validation."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd


def candidates(y, p):
    order = np.argsort(-p, kind="stable")
    s = p[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    fn = int(y.sum()) - tp
    tn = len(y) - int(y.sum()) - fp
    recall = tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = 2 * tp / (2 * tp + fp + fn)
    picks = {"max_F1": f1.argmax(), "max_balanced_accuracy": (recall+spec).argmax()}
    for goal in (70, 80, 90):
        picks[f"sensitivity_{goal}"] = np.flatnonzero(100*tp >= goal*(tp+fn))[0]
    return {name: float(s[ends[i]]) for name, i in picks.items()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from ml.evaluation.calibrate_lstm import (NN, SPLIT, check, collect, evaluate,
        load_splits, calculate_fingerprint, load_clinical_model, ProbabilityCalibrator,
        UnifiedPreprocessingPipeline, torch, plt)
    from sklearn.metrics import confusion_matrix
    from scipy.special import expit

    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    folder = parser.parse_args().calibration
    torch.set_num_threads(2)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    cp = NN / "best_clinical_model.pt"
    calpath = folder / "calibrator.json"
    manifest = load_splits()
    check(calculate_fingerprint(manifest) == SPLIT == report["fingerprint"]
          and manifest.patient_id.is_unique and set(manifest.source) == {"A"}, "Split mismatch")
    check(report["model_sha256"] == digest(cp) and report["epoch"] == 5
          and report["method"] == "logistic", "Calibration provenance mismatch")
    model, _, ck = load_clinical_model(cp, device=torch.device("cpu"))
    check(ck["epoch"] == 5 and not ck["development_run"] and ck["fingerprint"] == SPLIT,
          "Wrong checkpoint")
    model.eval()
    pipe = UnifiedPreprocessingPipeline.load(NN / "preprocessing")
    check(list(pipe.get_clinical_feature_names()) == list(ck["feature_names"]), "Feature order")
    cal = ProbabilityCalibrator.load(calpath)
    z, y = collect(model, pipe, manifest, "validation", (3050, 118499, 2563))
    p = np.asarray(cal.predict_proba(z), dtype=float).reshape(-1)
    metrics, _ = evaluate(y, p)
    for key, value in metrics.items():
        check(np.isclose(value, report["calibrated"][key], atol=1e-7, rtol=1e-5), key)
    print("File 33 metrics reproduced")
    print("Score range", p.min(), p.max())
    cuts = candidates(y, p)
    rows = []
    for name, t in {"raw_0.5": .5, "calibrated_0.5": .5, **cuts}.items():
        flag = (expit(z) if name == "raw_0.5" else p) >= t
        tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[0, 1]).ravel())
        sensitivity = tp/(tp+fn)
        specificity = tn/(tn+fp)
        if name.startswith("sensitivity_"):
            goal = int(name.split("_")[1])
            check(100*tp >= goal*(tp+fn) and 100*y[p > t].sum() < goal*(tp+fn),
                  "Sensitivity cutoff verification failed")
        rows.append(dict(rule=name, threshold=t, sensitivity=sensitivity,
                         specificity=specificity, precision=tp/(tp+fp) if tp+fp else None,
                         f1=2*tp/(2*tp+fp+fn), balanced_accuracy=(sensitivity+specificity)/2,
                         tp=tp, fp=fp, tn=tn, fn=fn, flagged_hours=tp+fp))
    table = pd.DataFrame(rows).set_index("rule")
    print(table[["threshold","sensitivity","specificity","precision","f1"]].to_string())
    print(table[["tp","fp","tn","fn","flagged_hours"]].to_string())
    data = pd.DataFrame(dict(score=p, target=y))
    bins = data.groupby(pd.qcut(data.score, 10, duplicates="drop"), observed=True).agg(
        hours=("score","size"), mean_score=("score","mean"), observed=("target","mean"),
        minimum=("score","min"), maximum=("score","max")).reset_index(drop=True)
    check(bins.hours.sum() == len(y), "Incomplete bins")
    print("Equal-frequency reliability groups")
    print(bins.to_string(index=False))
    out = Path("artifacts/metrics/clinical_thresholds") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    table.to_csv(out / "thresholds.csv")
    bins.to_csv(out / "reliability.csv", index=False)
    result = dict(split="Set A validation", unit="hour", comparator=">=", fingerprint=SPLIT,
                  model_sha256=digest(cp), calibrator_sha256=digest(calpath),
                  calibration_folder=str(folder), calibrated_candidates=cuts,
                  selected_threshold=None, clinically_validated=False)
    path = out / "candidates.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    check(json.loads(path.read_text()) == result, "JSON readback")
    fig, (a,b) = plt.subplots(1,2,figsize=(12,5), constrained_layout=True)
    bound = max(bins.mean_score.max(), bins.observed.max()) * 1.1
    a.plot([0,bound],[0,bound],"--",color="gray")
    a.scatter(bins.mean_score, bins.observed)
    a.set(title="Calibration by score group",xlabel="Mean calibrated score",ylabel="Positive fraction")
    subset = table.loc[list(cuts)]
    subset[["sensitivity","specificity","precision"]].plot.barh(ax=b)
    b.set(title="Hourly cutoff trade-offs",xlim=(0,1),ylabel="")
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,fontsize=8)
    fig.suptitle("Set A validation | 118,499 observation hours")
    fig.savefig(out / "thresholds.png", dpi=180)
    plt.close(fig)
    print("Saved", out)
    print("THRESHOLD COMPARISON PASSED")


if __name__ == "__main__":
    main()
