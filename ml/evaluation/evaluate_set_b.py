"""Fixed hourly evaluation. Run from project root with trusted local checkpoints."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics as m

LOCK = "10d4f15e6c66bd11053f0198eed2972e2b6c9b53bebf708bef2c4baa4daf03cc"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(y, p, t):
    require(y.shape == p.shape and np.all((p >= 0) & (p <= 1)), "Invalid scores")
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    sensitivity = tp/(tp+fn)
    specificity = tn/(tn+fp)
    return dict(threshold=float(t), tp=tp, fp=fp, tn=tn, fn=fn,
                sensitivity=sensitivity, specificity=specificity,
                precision=tp/(tp+fp) if tp+fp else None,
                accuracy=(tp+tn)/len(y), balanced_accuracy=(sensitivity+specificity)/2,
                f1=2*tp/(2*tp+fp+fn), flagged_hours=tp+fp,
                auroc=float(m.roc_auc_score(y,p)), ap=float(m.average_precision_score(y,p)),
                brier=float(m.brier_score_loss(y,p)), log_loss=float(m.log_loss(y,p)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    audit = parser.parse_args().audit
    import torch
    import joblib
    from scipy.special import expit
    from ml.evaluation.compare_clinical import (LR, DATA, SPLIT, load_clinical_model,
        UnifiedPreprocessingPipeline, PhysioNetDataset, load_splits, calculate_fingerprint, plt)
    from ml.evaluation.calibration import ProbabilityCalibrator
    torch.set_num_threads(2)
    decision = Path("artifacts/models/clinical_lstm/decision/thresholds.json")
    require(digest(decision) == LOCK, "Frozen configuration changed")
    cfg = read(decision)
    report = read(audit / "report.json")
    hashes = read(audit / "manifest.json")
    require(report["passed"] and report["decision_sha256"] == LOCK
            and len(hashes) == report["verified_count"] == 20000, "Audit mismatch")
    folder = DATA / "training_setB"
    require({p.relative_to(folder).as_posix() for p in folder.rglob("*.psv")} == set(hashes),
            "Set B file list changed")
    a = load_splits()
    require(calculate_fingerprint(a) == cfg["manifest_sha256"] == SPLIT, "Split mismatch")
    require(not set(a["sha256"]).intersection(hashes.values()), "Identical file across A and B")
    require(not set(a.patient_id.astype(str)).intersection(Path(n).stem for n in hashes),
            "Record ID collision")
    for key in ("model","calibrator"):
        require(digest(cfg[key+"_path"]) == cfg[key+"_sha256"], key+" changed")
    require(cfg["thresholds_frozen"] and cfg["comparison_operator"] == ">="
            and not cfg["set_b_used_for_threshold_selection"], "Decision mismatch")
    primary, secondary = (cfg[k]["threshold"] for k in ("primary","secondary"))
    baseline = read(LR / "baseline_report.json")
    require(not baseline["development_run"] and baseline["manifest_fingerprint"] == SPLIT
            and baseline["validation_metrics"]["threshold"] == .5, "Baseline mismatch")
    lr_path = LR / "logistic_regression.joblib"
    saved = joblib.load(lr_path)
    lr = saved["model"]
    require(list(lr.classes_) == [0,1], "Baseline class order")
    net, _, ck = load_clinical_model(Path(cfg["model_path"]), device=torch.device("cpu"))
    net.eval()
    require(ck["fingerprint"] == SPLIT and ck["epoch"] == 5 and not ck["development_run"],
            "LSTM mismatch")
    cal = ProbabilityCalibrator.load(Path(cfg["calibrator_path"]))
    pipes = [UnifiedPreprocessingPipeline.load(p) for p in
             (LR / "preprocessing", Path(cfg["preprocessing_path"]))]
    for pipe, meta in zip(pipes, (saved,ck)):
        names = list(pipe.get_clinical_feature_names())
        require(len(names) == 116 and names == list(meta["feature_names"]), "Feature mismatch")
    print("Verified decisions, models and feature order", flush=True)
    ds = PhysioNetDataset(root_dir=str(DATA), source="B", max_patients=None)
    require(len(ds) == 20000, "Loader count mismatch")
    seen, parts = set(), []
    offsets = 0
    tested = False
    with torch.no_grad():
        for start in range(0,len(ds),16):
            records = []
            for i in range(start,start+16):
                r = dict(ds[i])
                name = str(r["patient_id"]).removeprefix("B_") + ".psv"
                require(name in hashes and name not in seen, "Unexpected or repeated record")
                seen.add(name)
                data = (folder/name).read_bytes()
                require(hashlib.sha256(data).hexdigest() == hashes[name], "Set B hash mismatch")
                lines = data.decode("utf-8-sig").splitlines()
                cols = lines[0].split("|")
                x = np.asarray(r["features"]).copy()
                hours = np.array([float(line.split("|")[-2]) for line in lines[1:]])
                y = np.array([float(line.split("|")[-1]) for line in lines[1:]])
                require(x.shape == (len(hours),40) and np.array_equal(x[:,39],hours)
                        and np.array_equal(np.asarray(r["labels"]).reshape(-1),y)
                        and np.all(np.diff(hours)==1), "Loader altered timeline or labels")
                offsets += int(hours[0]>1)
                # EtCO2 was never observed in Set A. Preserve the training missingness convention.
                j = cols.index("EtCO2")
                x[:,j] = np.nan
                r["features"] = x
                if "observed_mask" in r:
                    mask = np.asarray(r["observed_mask"]).copy()
                    mask[:,j] = 0
                    r["observed_mask"] = mask
                records.append(r)
            target = np.concatenate([np.asarray(r["labels"]).reshape(-1) for r in records])
            lengths = [len(r["features"]) for r in records]
            offset = next((i for i,r in enumerate(records) if r["features"][0,39]>1),None)
            batches = []
            for pipe in pipes:
                batch = pipe.prepare_clinical_batch(records)
                v, mask = batch["features"], batch["valid_mask"]
                expected = torch.arange(v.size(1))[None,:] < torch.tensor(lengths)[:,None]
                require(mask.dtype == torch.bool and torch.equal(mask,expected)
                        and batch["lengths"].tolist() == lengths
                        and np.array_equal(batch["labels"][mask].numpy(),target)
                        and torch.isfinite(v[mask]).all(), "Invalid batch")
                if offset is not None and not tested:
                    raw = records[offset]["features"]
                    n = max(1,len(raw)//2)
                    prefix = pipe.prepare_clinical_inference(raw[:n])["features"][0]
                    torch.testing.assert_close(prefix,v[offset,:n],atol=1e-5,rtol=1e-5)
                batches.append(batch)
            if offset is not None and not tested:
                print("Offset patient prefix and batch consistency passed for both pipelines")
                tested = True
            u,b = batches
            p = lr.predict_proba(u["features"][u["valid_mask"]].numpy())[:,1]
            z = net(b["features"],b["lengths"])[b["valid_mask"]].numpy().astype(float)
            require(np.isfinite(z).all(), "Invalid logits")
            parts.append((target,p,z))
            if len(seen)%800 == 0:
                print(f"Verified and scored {len(seen)}/20000",flush=True)
    y,p,z = [np.concatenate(c).astype(float) for c in zip(*parts)]
    require(seen == set(hashes) and offsets == 1296 and tested and len(y)==761995
            and set(np.unique(y)) == {0,1}, "Coverage mismatch")
    q = np.asarray(cal.predict_proba(z),dtype=float).reshape(-1)
    results = {name:score(y,s,t) for name,s,t in [
        ("LR_raw",p,.5), ("LSTM_raw",expit(z),.5),
        ("LSTM_primary",q,primary), ("LSTM_secondary",q,secondary)]}
    table = pd.DataFrame(results)
    print("Offset records", offsets, "Hours",len(y),"Positive hours",int(y.sum()))
    print(table.to_string())
    out = Path("artifacts/metrics/set_b") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    summary = dict(dataset="Set B", patients=len(seen), hours=len(y), positive_hours=int(y.sum()),
                   prevalence=float(y.mean()), offset_records=offsets, decision_sha256=LOCK,
                   baseline_sha256=digest(lr_path), manifest_sha256=digest(audit/"manifest.json"),
                   official_sha256=report["official_sha256"], EtCO2="masked as missing",
                   clinically_validated=False, hourly_metrics=results)
    file = out / "report.json"
    file.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    require(read(file)==summary,"Report readback failed")
    table.to_csv(out/"metrics.csv",index_label="metric")
    fig,(roc,pr)=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for label,s in [("LR_raw",p),("LSTM_primary",q)]:
        f,t,_=m.roc_curve(y,s)
        precision,recall,_=m.precision_recall_curve(y,s)
        roc.plot(f,t,label=f"{label} AUROC {results[label]['auroc']:.4f}")
        pr.step(recall,precision,where="post",label=f"{label} AP {results[label]['ap']:.4f}")
    roc.plot([0,1],[0,1],"--",color="gray")
    pr.axhline(y.mean(),ls="--",color="gray",label=f"Prevalence {y.mean():.2%}")
    roc.set(xlabel="False positive rate",ylabel="Sensitivity")
    pr.set(xlabel="Recall",ylabel="Precision")
    for ax in (roc,pr):
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("Set B | Hourly evaluation | 20,000 records")
    fig.savefig(out/"comparison.png",dpi=170)
    plt.close(fig)
    print("Saved",out)
    print("SET B HOURLY EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
