"""Exploratory first-alert analysis. Inferred onset only, no threshold fitting."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

LOCK = "10d4f15e6c66bd11053f0198eed2972e2b6c9b53bebf708bef2c4baa4daf03cc"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing(records):
    counts = dict(negative_records=0,negative_with_alert=0,positive_records=0,
                  positive_at_first_row=0,too_early=0,within_1_to_6_hours=0,
                  at_or_after_inferred_onset=0,no_alert=0)
    leads = []
    for labels,alerts in records:
        pos = np.flatnonzero(labels)
        hit = np.flatnonzero(alerts)
        if not len(pos):
            counts["negative_records"] += 1
            counts["negative_with_alert"] += int(len(hit)>0)
            continue
        counts["positive_records"] += 1
        if pos[0] == 0:
            counts["positive_at_first_row"] += 1
            continue
        if not len(hit):
            counts["no_alert"] += 1
            continue
        lead = int(pos[0]+6-hit[0])
        key = ("too_early" if lead>6 else "within_1_to_6_hours" if lead>0
               else "at_or_after_inferred_onset")
        counts[key] += 1
        if 1 <= lead <= 6:
            leads.append(lead)
    eligible = counts["positive_records"]-counts["positive_at_first_row"]
    require(eligible>0 and counts["negative_records"]>0,"Missing comparison groups")
    require(eligible==sum(counts[k] for k in ("too_early","within_1_to_6_hours",
            "at_or_after_inferred_onset","no_alert")), "Timing count mismatch")
    counts.update(eligible_positive=eligible, timely_fraction=len(leads)/eligible,
                  negative_alert_fraction=counts["negative_with_alert"]/counts["negative_records"],
                  median_hours_among_timely=float(np.median(leads)) if leads else None)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    audit = parser.parse_args().audit
    import torch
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
    net, _, ck = load_clinical_model(Path(cfg["model_path"]), device=torch.device("cpu"))
    net.eval()
    require(ck["fingerprint"] == SPLIT and ck["epoch"] == 5 and not ck["development_run"],
            "LSTM mismatch")
    cal = ProbabilityCalibrator.load(Path(cfg["calibrator_path"]))
    prior=read("artifacts/metrics/set_b/20261218_235939_303967/report.json")
    require(prior["decision_sha256"]==LOCK and prior["manifest_sha256"]==digest(audit/"manifest.json"),
            "File 37 provenance mismatch")
    pipes=[UnifiedPreprocessingPipeline.load(Path(cfg["preprocessing_path"]))]
    require(list(pipes[0].get_clinical_feature_names())==list(ck["feature_names"]), "Feature mismatch")
    sizes=[]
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
                print("Offset patient prefix and batch consistency passed for clinical pipeline")
                tested = True
            b = batches[0]
            z = net(b["features"],b["lengths"])[b["valid_mask"]].numpy().astype(float)
            require(np.isfinite(z).all(), "Invalid logits")
            parts.append((target,z))
            sizes.extend(lengths)
            if len(seen)%800 == 0:
                print(f"Verified and scored {len(seen)}/20000",flush=True)
    y,z=[np.concatenate(c).astype(float) for c in zip(*parts)]
    require(seen==set(hashes) and offsets==1296 and tested and len(y)==sum(sizes)==761995
            and y.sum()==10780,"Coverage mismatch")
    q=np.asarray(cal.predict_proba(z),dtype=float).reshape(-1)
    require(q.shape==y.shape and np.all((q>=0)&(q<=1)),"Invalid scores")
    cuts=np.cumsum(sizes)[:-1]
    records=np.split(y,cuts)
    require(all(np.all(np.diff(r)>=0) for r in records),"Nonmonotone labels require review")
    results={}
    for key in ("primary","secondary"):
        threshold=cfg[key]["threshold"]
        positive=q>=threshold
        counts=dict(tp=int(y[positive].sum()),fp=int((1-y[positive]).sum()),
                    fn=int(y[~positive].sum()),tn=int((1-y[~positive]).sum()))
        old=prior["hourly_metrics"]["LSTM_"+key]
        require(old["threshold"]==threshold and all(old[k]==v for k,v in counts.items()),
                "Hourly counts differ from File 37")
        results[key]=dict(threshold=threshold,**timing(zip(records,np.split(positive,cuts))))
    print("Both File 37 hourly confusion matrices reproduced")
    frame=pd.DataFrame(results)
    print(frame.to_string())
    out=Path("artifacts/metrics/early_warning")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    frame.to_csv(out/"timing.csv",index_label="metric")
    payload=dict(dataset="Set B",records=len(sizes),decision_sha256=LOCK,
                 rule="First threshold crossing only. First positive label plus six hours estimates onset. Exclude first-row positives from timing.",
                 exploratory=True,clinically_validated=False,results=results)
    path=out/"report.json"
    path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    require(read(path)==payload,"Report readback failed")
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    chart=frame.loc[["too_early","within_1_to_6_hours","at_or_after_inferred_onset","no_alert"]].T
    chart.columns=["Over 6 h before","1 to 6 h before","At or after","No alert"]
    chart.plot.barh(stacked=True,ax=ax,color=["#8799aa","#197a74","#e4a143","#a74745"])
    ax.set(title="Set B | First alert relative to inferred onset",xlabel="Positive records with observable label transition")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=4,fontsize=8)
    fig.savefig(out/"timing.png",dpi=180)
    plt.close(fig)
    print("Saved",out)
    print("FILE 41 TIMING CHECKS PASSED")


if __name__=="__main__":
    main()
