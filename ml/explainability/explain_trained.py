"""Local research examples. Exact hour-group Shapley values and independent Grad-CAM."""
from datetime import datetime
from pathlib import Path
from math import comb
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

H = 8


def shapley(values):
    # Each bit denotes one hour of the preprocessed sequence.
    n = len(values).bit_length()-1
    if len(values) != 2**n or not np.isfinite(values).all():
        raise ValueError("Invalid coalition scores")
    return np.array([sum((values[k | (1<<i)]-values[k]) /
                         (n*comb(n-1,k.bit_count())) for k in range(2**n)
                         if not k & (1<<i)) for i in range(n)])


def plot_hours(out, phi):
    fig, ax = plt.subplots(figsize=(9,4),constrained_layout=True)
    ax.bar(range(1,H+1),phi,color=["#ac4535" if x>0 else "#23648a" for x in phi])
    ax.axhline(0,color="black",lw=.8)
    ax.set(title="ICU example | Contribution to the hour 8 model logit",
           xlabel="Recorded hour",ylabel="Shapley contribution (logit units)")
    fig.savefig(out/"clinical_shap.png",dpi=180)
    plt.close(fig)


def plot_cam(out, image, heat, name):
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
    for ax,title in zip(axes,["Model input","Relative activation","Grad-CAM overlay"]):
        ax.set_title(title)
        ax.set_axis_off()
    for i in (0,2):
        axes[i].imshow(image,cmap="gray")
    for i in (1,2):
        axes[i].imshow(heat,cmap="inferno",vmin=0,vmax=1,alpha=1 if i==1 else .45)
    fig.suptitle("NIH X-ray | "+name+" model response | Research example")
    fig.savefig(out/"imaging_gradcam.png",dpi=180)
    plt.close(fig)


def clinical(out, service):
    import torch
    from ml.training.train_icu import load_clinical_model
    from ml.preprocessing.pipeline import UnifiedPreprocessingPipeline
    from ml.data.clinical_splits import load_splits, calculate_fingerprint
    from ml.data.physionet_loader import PhysioNetDataset
    from ml.evaluation.calibration import ProbabilityCalibrator
    from ml.inference.integrated_predictor import check
    cfg=service.cfg
    model,_,ck=load_clinical_model(Path(cfg["model_path"]),device=torch.device("cpu"))
    model.eval()
    pipe=UnifiedPreprocessingPipeline.load(Path(cfg["preprocessing_path"]))
    split=load_splits()
    check(calculate_fingerprint(split)==ck["fingerprint"]==cfg["manifest_sha256"],"Wrong split")
    groups=dict(zip(split.patient_id.astype(str),split.split))
    ds=PhysioNetDataset(root_dir="data/raw/physionet2019",source="A",max_patients=None)
    background=[]
    used=set()
    sample=None
    for i in range(len(ds)):
        r=ds[i]
        key=str(r["patient_id"]).removeprefix("A_")
        if key in used or len(r["features"])<H:
            continue
        x=np.array(r["features"][:H],dtype=float,copy=True)
        x[:,7]=np.nan
        if groups[key]=="train" and len(background)<8:
            background.append(pipe.prepare_clinical_inference(x)["features"][0])
        elif groups[key]=="validation" and sample is None:
            sample=x
        else:
            continue
        used.add(key)
        if len(used)==9:
            break
    check(len(used)==9 and sample is not None,"Missing independent examples")
    target=pipe.prepare_clinical_inference(sample)["features"][0]
    bg=torch.stack(background)
    check(tuple(bg.shape)==(8,H,116) and tuple(target.shape)==(H,116),"Feature shape")
    masks=(torch.arange(1<<H)[:,None] & (1<<torch.arange(H)))!=0
    values=[]
    with torch.inference_mode():
        for block in masks.split(4):
            inputs=torch.where(block[:,None,:,None],target[None,None,:,:],bg[None,:,:,:])
            inputs=inputs.reshape(-1,H,116)
            lengths=torch.full((len(inputs),),H,dtype=torch.long)
            logits=model(inputs,lengths)[:,-1].reshape(len(block),len(bg))
            values.extend(logits.double().mean(1).tolist())
    phi=shapley(values)
    err=abs(values[0]+phi.sum()-values[-1])
    check(err<1e-7,"Shapley sum check failed")
    cal=ProbabilityCalibrator.load(Path(cfg["calibrator_path"]))
    prob=float(np.asarray(cal.predict_proba(np.array([values[-1]]))).reshape(-1)[0])
    direct=service.predict(clinical_features=sample)["result"]["latest_probability"]
    check(np.isclose(prob,direct,atol=1e-5),"Clinical prediction mismatch")
    plot_hours(out,phi)
    pd.DataFrame({"recorded_hour":range(1,H+1),"logit_contribution":phi}).to_csv(
        out/"clinical_shap.csv",index=False)
    print("Clinical SHAP sum and predictor consistency passed",flush=True)
    return dict(source="Set A validation",hours=H,background_train_records=len(bg),
                baseline_logit=values[0],hour_8_logit=values[-1],sum_error=float(err),
                method="Exact Shapley over 8 processed hour groups with 8 training references")


def imaging(out):
    import torch
    from ml.inference.integrated_predictor import IMAGE, check
    from ml.training.train_imaging import (ImagingClassifier, ImagingTrainingConfig,
        NIHChestXrayDataset,get_validation_transforms)
    ck=torch.load(IMAGE,map_location="cpu",weights_only=True)
    cfg=ImagingTrainingConfig(**dict(ck["config"],pretrained=False))
    model=ImagingClassifier(cfg)
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.eval()
    model.requires_grad_(False)
    ds=NIHChestXrayDataset(root_dir=cfg.data_root,split="train_val",
                          transform=get_validation_transforms(cfg.image_size))
    names=ck["class_names"]
    check(names==list(ds.DISEASES),"Class order")
    # First Effusion-labelled example, chosen before scoring.
    idx=next(i for i,v in enumerate(ds.data["Finding Labels"]) if "Effusion" in v.split("|"))
    sample=ds[idx]
    x=sample["image"].unsqueeze(0).requires_grad_(True)
    j=names.index("Effusion")
    with torch.no_grad():
        reference=model(x).detach()
    captured=[]
    def capture(module,args,output):
        captured.append(output)
        return output.clone()
    layers=[(n,m) for n,m in model.encoder.named_modules() if isinstance(m,torch.nn.BatchNorm2d)]
    layer_name,layer=layers[-1]
    check(layer.num_features==1024,"Unexpected DenseNet target layer")
    hook=layer.register_forward_hook(capture)
    try:
        scores=model(x)
        torch.testing.assert_close(scores,reference,atol=1e-5,rtol=1e-5)
        check(len(captured)==1,"Unexpected feature map count")
        activation=captured[0]
        gradient=torch.autograd.grad(scores[0,j],activation)[0]
        heat=(gradient.mean((2,3),keepdim=True)*activation).sum(1,keepdim=True).relu()
        check(torch.isfinite(heat).all() and heat.max()>0,"No positive Grad-CAM activation")
        heat=torch.nn.functional.interpolate(heat,size=x.shape[-2:],mode="bilinear",align_corners=False)
        heat=(heat/heat.max()).detach().numpy()[0,0]
    finally:
        hook.remove()
    plot_cam(out,x.detach().numpy()[0,0],heat,names[j])
    print("Grad-CAM feature gradients and logit consistency passed")
    return dict(source="NIH train_val illustration",target=names[j],
                layer="encoder."+layer_name,map_shape=list(activation.shape[-2:]),
                uncalibrated_score=float(reference.sigmoid()[0,j]),localization_validated=False)


def main():
    import torch
    from ml.inference.integrated_predictor import IntegratedPredictor
    torch.set_num_threads(2)
    service=IntegratedPredictor()
    out=Path("artifacts/plots/trained_explanations")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Independent explanation examples",out,flush=True)
    report=dict(clinical=clinical(out,service),imaging=imaging(out),
                paired=False,clinically_validated=False)
    for filename in ("clinical_shap.png","imaging_gradcam.png"):
        with Image.open(out/filename) as im:
            im.verify()
    payload=json.dumps(report,indent=2,allow_nan=False)
    (out/"report.json").write_text(payload,encoding="utf-8")
    print(payload)
    print("FILE 40 EXPLANATION CHECKS PASSED")


if __name__=="__main__":
    main()
