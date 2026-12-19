"""Research interface for separate ICU and NIH predictions. No paired inference."""
import hashlib
import inspect
import json
from pathlib import Path

DECISION = Path("artifacts/models/clinical_lstm/decision/thresholds.json")
LOCK = "10d4f15e6c66bd11053f0198eed2972e2b6c9b53bebf708bef2c4baa4daf03cc"
IMAGE = Path("artifacts/metrics/imaging_test/20261219_162644_887116/imaging_research.pt")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_json(obj):
    json.dumps(obj, allow_nan=False)
    return obj


class IntegratedPredictor:
    """Load once from the project root. Each call uses exactly one modality."""

    def __init__(self):
        import torch
        from ml.inference.predictor import SepsisPredictor
        check(sha(DECISION) == LOCK, "Frozen decision file changed")
        cfg = json.loads(DECISION.read_text(encoding="utf-8"))
        for name in ("model", "calibrator"):
            check(sha(cfg[name+"_path"]) == cfg[name+"_sha256"], name+" changed")
        check(cfg["thresholds_frozen"] and cfg["comparison_operator"] == ">=", "Decision rule")
        self.threshold = cfg["primary"]["threshold"]
        self.cfg = cfg
        source = Path("artifacts/models/imaging/full/best_imaging_model.pt")
        image = torch.load(IMAGE, map_location="cpu", weights_only=True)
        check(image["development_run"] is False and image["epoch"] == 3 and
              image["source_sha256"] == sha(source), "Wrong imaging export")
        original = torch.load(source, map_location="cpu", weights_only=True)
        check(original["class_names"] == image["class_names"] and
              original["config"] == image["config"], "Image metadata mismatch")
        a, b = original["model_state_dict"], image["model_state_dict"]
        check(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
              "Export differs from trained image model")
        self.predictor = SepsisPredictor(device="cpu", development_mode=False)
        self.predictor.load_clinical_checkpoint(
            Path(cfg["model_path"]), Path(cfg["preprocessing_path"]),
            calibration_path=Path(cfg["calibrator_path"]))
        self.predictor.load_imaging_checkpoint(IMAGE)
        status = self.predictor.get_status()
        check(all(status[key] for key in ("clinical_model_loaded","clinical_pipeline_loaded",
              "calibrator_loaded","imaging_model_loaded")) and not status["multimodal_enabled"],
              "Unexpected predictor status")

    def predict(self, *, clinical_features=None, image=None):
        import numpy as np
        if (clinical_features is None) == (image is None):
            raise ValueError("Supply exactly one independent input. Fusion disabled.")
        if image is not None:
            result = self.predictor.predict_image(image, top_k=14)
            return checked_json(dict(task="NIH X-ray findings", calibrated=False,
                                     clinically_validated=False, result=result))
        x = np.array(clinical_features, dtype=np.float64, copy=True)
        check(x.ndim == 2 and len(x)>0 and x.shape[1]==40 and not np.isinf(x).any(),
              "Expected hourly PhysioNet features in original 40-column order")
        x[:,7] = np.nan  # EtCO2 was entirely missing during training
        result = self.predictor.predict_clinical(x, include_hourly=True)
        scores = np.asarray(result["hourly_probabilities"])
        latest = float(result["latest_probability"])
        check(scores.shape == (len(x),) and np.all((scores>=0)&(scores<=1))
              and 0<=latest<=1 and np.isclose(latest,scores[-1]), "Invalid clinical output")
        return checked_json(dict(task="Hourly PhysioNet label", calibrated=True,
                    clinically_validated=False, threshold=self.threshold,
                    above_research_threshold=latest>=self.threshold, result=result))


def self_test():
    import numpy as np
    import torch
    from ml.data.physionet_loader import PhysioNetDataset
    from ml.data.clinical_splits import load_splits
    from ml.training.train_imaging import NIHChestXrayDataset, get_validation_transforms
    from ml.preprocessing.pipeline import UnifiedPreprocessingPipeline
    from ml.evaluation.calibration import ProbabilityCalibrator
    from ml.training.train_icu import load_clinical_model
    import ml.models.fusion.multimodal_model as module
    torch.set_num_threads(2)
    service = IntegratedPredictor()
    print("Both research checkpoints and calibrator loaded")
    for kwargs in ({}, {"clinical_features":object(), "image":object()}):
        try:
            service.predict(**kwargs)
        except ValueError as exc:
            check("Fusion disabled" in str(exc), "Unexpected rejection")
        else:
            raise AssertionError("Input guard failed")
    print("Empty and mixed requests rejected")
    classes = [c for _,c in inspect.getmembers(module, inspect.isclass)
               if c.__module__ == module.__name__ and issubclass(c,torch.nn.Module)
               and "linked_data_enabled" in inspect.signature(c).parameters]
    check(len(classes)==1, "Cannot uniquely identify fusion architecture")
    arch = classes[0](pretrained_image=False, linked_data_enabled=False).eval()
    check(not arch.linked_data_enabled, "Fusion must stay disabled")
    cfg = service.cfg
    clinical,_,ck = load_clinical_model(Path(cfg["model_path"]),device=torch.device("cpu"))
    clinical.eval()
    image_ck = torch.load(IMAGE,map_location="cpu",weights_only=True)
    for branch, state in [(arch.clinical_encoder, ck), (arch.image_encoder, image_ck)]:
        weights = {k.removeprefix("encoder."):v for k,v in state["model_state_dict"].items()
                   if k.startswith("encoder.")}
        branch.load_state_dict(weights,strict=True)
        branch.eval()
    print("Both encoder state dictionaries loaded strictly")
    rows = load_splits()
    val = set(rows.loc[rows.split=="validation","patient_id"].astype(str))
    ds = PhysioNetDataset(root_dir="data/raw/physionet2019",source="A",max_patients=None)
    record = next(r for r in (ds[i] for i in range(len(ds)))
                  if str(r["patient_id"]).removeprefix("A_") in val)
    x = np.asarray(record["features"]).copy()
    raw = x.copy()
    prediction = service.predict(clinical_features=x)
    np.testing.assert_equal(x,raw)
    pipe = UnifiedPreprocessingPipeline.load(Path(cfg["preprocessing_path"]))
    check(list(pipe.get_clinical_feature_names())==list(ck["feature_names"]), "Feature order")
    batch = pipe.prepare_clinical_batch([record])
    args = batch["features"], batch["lengths"]
    with torch.inference_mode():
        embedding = arch.clinical_encoder(*args)
        check(tuple(embedding.shape)==(1,256) and torch.isfinite(embedding).all(),"ICU embedding")
        torch.testing.assert_close(embedding,clinical.encoder(*args))
        logits = clinical(*args).reshape(-1).numpy().astype(float)
    cal = ProbabilityCalibrator.load(Path(cfg["calibrator_path"]))
    np.testing.assert_allclose(prediction["result"]["hourly_probabilities"],
                               np.asarray(cal.predict_proba(logits)).reshape(-1),atol=1e-5,rtol=1e-5)
    print("Clinical embedding (1, 256) and independent calibration check passed")
    images = NIHChestXrayDataset(root_dir="data/raw/nih_chestxray14",split="train_val",
                                transform=get_validation_transforms(224))
    sample = images[0]
    path = images.image_paths[sample["filename"]]
    result = service.predict(image=path)
    check(result==service.predict(image=path),"Nondeterministic image output")
    with torch.inference_mode():
        features = arch.image_encoder(sample["image"].unsqueeze(0))
        check(tuple(features.shape)==(1,256) and torch.isfinite(features).all(),"Image embedding")
    print("Image embedding (1, 256) and repeatable image prediction passed")
    print("Independent JSON responses passed")
    print("Architecture only: combined width", arch.image_embedding_dim+arch.clinical_embedding_dim,
          "| fusion width",arch.fusion_dim)
    print("No paired forward pass or fusion score. No fusion weights saved.")
    print("FILE 39 INDEPENDENT INTEGRATION PASSED")


if __name__ == "__main__":
    self_test()
