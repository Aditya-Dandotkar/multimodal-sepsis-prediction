"""Evaluate the Dec 19 NIH subset run. No training or threshold fitting."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn import metrics as m

ROOT = Path("artifacts/models/imaging/full")
SOURCE = ROOT / "best_imaging_model.pt"
HISTORY = ROOT / "training_history.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, s):
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, s >= .5, labels=[0, 1]).ravel())
    both = (tp+fn) > 0 and (tn+fp) > 0
    return dict(positive=tp+fn, negative=tn+fp, prevalence=float(y.mean()),
                auroc=float(m.roc_auc_score(y,s)) if both else None,
                ap=float(m.average_precision_score(y,s)) if both else None,
                precision=tp/(tp+fp) if tp+fp else None,
                sensitivity=tp/(tp+fn) if tp+fn else None,
                specificity=tn/(tn+fp) if tn+fp else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                tp=tp, fp=fp, tn=tn, fn=fn)


def summarize(y,s,names):
    rows = {name: metrics(y[:,i],s[:,i]) for i,name in enumerate(names)}
    valid = [r for r in rows.values() if r["auroc"] is not None]
    check(valid, "No evaluable findings")
    summary = {"evaluated_classes":len(valid)}
    for key in ("auroc","ap","precision","sensitivity","specificity","f1"):
        values = [r[key] for r in valid if r[key] is not None]
        summary["macro_"+key] = float(np.mean(values)) if values else None
        summary["defined_"+key] = len(values)
    return rows, summary


def plots(out, history, rows, y, s):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1,3,figsize=(13,4), constrained_layout=True)
    axes[0].plot(epochs,[r["training_loss"] for r in history],"o-",label="Training")
    for ax,key,title in zip(axes,["loss","macro_auroc","macro_auprc"],
                            ["Weighted loss","Macro AUROC","Macro average precision"]):
        ax.plot(epochs,[r["validation"][key] for r in history],"o-",color="#c85b26",label="Validation")
        ax.axvline(3,ls=":",color="gray",label="Selected epoch")
        ax.set(title=title,xlabel="Epoch",xticks=epochs)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(out/"learning_curves.png",dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,6), constrained_layout=True)
    frame = pd.DataFrame.from_dict(rows,orient="index").sort_values("auroc")
    for ax,key,title in zip(axes,["auroc","ap"],["AUROC","Average precision"]):
        ax.barh(frame.index,frame[key],color="#2c6886")
        if key=="ap":
            ax.scatter(frame.prevalence,frame.index,color="#bc481a",label="Positive fraction")
            ax.legend()
        else:
            ax.axvline(.5,ls="--",color="gray")
        ax.set(title=title,xlim=(0,1))
    fig.suptitle("NIH test subset | 967 images from 62 patients")
    fig.savefig(out/"findings.png",dpi=180)
    plt.close(fig)
    for kind in ("roc","precision_recall"):
        fig, axes = plt.subplots(4,4,figsize=(13,11),constrained_layout=True)
        for i, (name,r) in enumerate(rows.items()):
            ax = axes.flat[i]
            ax.set(xlim=(0,1),ylim=(0,1.02),title=name.replace("_"," "))
            if r["auroc"] is None:
                ax.text(.2,.5,"Single class")
                continue
            if kind=="roc":
                f,t,_ = m.roc_curve(y[:,i],s[:,i])
                ax.plot(f,t)
                ax.plot([0,1],[0,1],"--",color="gray")
            else:
                p,rec,_ = m.precision_recall_curve(y[:,i],s[:,i])
                ax.step(rec,p,where="post")
                ax.axhline(r["prevalence"],ls="--",color="gray")
        for ax in axes.flat[len(rows):]:
            ax.set_visible(False)
        fig.supxlabel("False positive rate" if kind=="roc" else "Recall")
        fig.supylabel("Sensitivity" if kind=="roc" else "Precision")
        fig.savefig(out/(kind+".png"),dpi=160)
        plt.close(fig)
    for path in out.glob("*.png"):
        with Image.open(path) as im:
            im.verify()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-full-run",action="store_true",
                        help="Attest this is the completed 3183-image training run")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from ml.training.train_imaging import (ImagingClassifier, ImagingTrainingConfig,
        NIHChestXrayDataset, create_datasets, get_validation_transforms)
    from ml.inference.predictor import SepsisPredictor
    torch.set_num_threads(4)
    source_hash = sha(SOURCE)
    ck = torch.load(SOURCE,map_location="cpu",weights_only=True)
    check(ck.get("development_run",False) is False, "Explicit development or unknown status")
    if "development_run" not in ck:
        check(args.confirm_full_run, "Missing run flag. Confirm the completed training run first.")
    history = json.loads(HISTORY.read_text(encoding="utf-8-sig"))
    check([r["epoch"] for r in history]==list(range(1,7)), "Unexpected history")
    winner = max(history,key=lambda r:r["validation"]["macro_auprc"])
    check(ck["architecture"]=="DenseNet121ImageEncoder" and ck["dataset"]=="NIH ChestX-ray14"
          and ck["epoch"]==winner["epoch"]==3,"Unexpected model or best epoch")
    for key,expected in [("macro_auroc",.6583),("macro_auprc",.1060),("loss",1.4704)]:
        v = ck["metrics"][key]
        check(abs(v-expected)<.000051 and np.isclose(v,winner["validation"][key]),"Mismatch: "+key)
    names = list(ck["class_names"])
    check(names==list(NIHChestXrayDataset.DISEASES) and len(set(names))==14,"Class order mismatch")
    config = ImagingTrainingConfig(**dict(ck["config"],pretrained=False))
    check(config.seed==42 and config.validation_fraction==.2 and config.image_size==224,
          "Unexpected split or resize")
    train,val = create_datasets(config)
    test = NIHChestXrayDataset(root_dir=config.data_root,split="test",
                               transform=get_validation_transforms(config.image_size))
    frames = [part.dataset.data.iloc[part.indices] for part in (train,val)] + [test.data]
    ids = [set(f["Patient ID"].astype(str)) for f in frames]
    files = [list(f["Image Index"].astype(str)) for f in frames]
    check([len(f) for f in files]==[3183,849,967] and [len(g) for g in ids]==[1018,255,62],
          "Unexpected split sizes")
    check(len(set.union(*ids))==1335 and len(set(sum(files,[])))==4999,"Patient or image overlap")
    check(all(f["Patient ID"].notna().all() for f in frames),"Missing patient ID")
    print("Patient and filename separation passed")
    model = ImagingClassifier(config)
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.eval()

    @torch.inference_mode()
    def predict(ds, expected, label):
        ys, ps, seen = [], [], []
        for batch in DataLoader(ds,batch_size=4,shuffle=False,num_workers=0):
            x = batch["image"]
            check(tuple(x.shape[1:])==(3,224,224) and torch.isfinite(x).all(),"Bad image input")
            y = batch["labels"].numpy()
            p = model(x).sigmoid().numpy()
            check(p.shape==y.shape==(len(x),14) and np.isin(y,[0,1]).all()
                  and np.isfinite(p).all(),"Invalid predictions or labels")
            ys.append(y)
            ps.append(p)
            seen.extend(batch["filename"])
            if len(seen)%200==0 or len(seen)==len(ds):
                print(label,len(seen),"/",len(ds),flush=True)
        check(seen==expected,"Image coverage mismatch")
        return np.vstack(ys), np.vstack(ps)

    vy,vs = predict(val,files[1],"Validation")
    _, validation = summarize(vy,vs,names)
    print("Validation AUROC and AP",validation["macro_auroc"],validation["macro_ap"])
    for key,ref in [("macro_auroc","macro_auroc"),("macro_ap","macro_auprc")]:
        check(abs(validation[key]-ck["metrics"][ref])<1e-4,"Validation reproduction failed: "+key)
    print("Validation metrics reproduced")
    out = Path("artifacts/metrics/imaging_test") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        export = Path(tmp)/"imaging_research.pt"
        bundle = {k:ck[k] for k in ("architecture","dataset","config","model_state_dict",
                                      "epoch","metrics","class_names")}
        bundle.update(development_run=False,clinically_validated=False,source_sha256=source_hash,
                      run_status_source="confirmed full subset run and reproduced validation")
        torch.save(bundle,export)
        predictor = SepsisPredictor(device="cpu",development_mode=False)
        predictor.load_imaging_checkpoint(export)
        check(predictor.get_status()["imaging_model_loaded"],"Predictor load failed")
        del predictor
        print("Research predictor load passed")
        y,s = predict(test,files[2],"Test")
        rows, macro = summarize(y,s,names)
        micro = metrics(y.ravel(),s.ravel())
        summary = dict(images=len(test),patients=len(ids[2]),threshold=.5,epoch=3,
                       source_sha256=source_hash,history_sha256=sha(HISTORY),calibrated=False,
                       clinically_validated=False,validation=validation,macro=macro,micro=micro,
                       per_class=rows)
        table = pd.DataFrame.from_dict(rows,orient="index")
        table.to_csv(out/"per_class.csv",index_label="finding")
        pd.DataFrame([{**macro,**{"micro_"+k:v for k,v in micro.items()}}]).to_csv(
            out/"summary.csv",index=False)
        report = out/"report.json"
        report.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        check(json.loads(report.read_text())==summary,"JSON readback failed")
        plots(out,history,rows,y,s)
        check(sha(SOURCE)==source_hash,"Source changed during evaluation")
        export.rename(out/export.name)
    print(table[["positive","auroc","ap","sensitivity","precision","f1"]].to_string())
    print("Macro",macro)
    print("Micro",micro)
    print("Saved",out)
    print("IMAGING TEST EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
