"""Independent research inference. Instantiate once per worker from the project root.

Call predict(rows=hourly_rows) with a JSON list of exact COLUMNS dictionaries
(null for unavailable observations), or predict(image_bytes=uploaded_bytes).
Enforce authentication and request limits before parsing uploads in the API.
Map InvalidInput to 422. Keep internal model errors private. No clinical alerts.
"""
import csv
import io
import json
import math
import tempfile
import threading
from pathlib import Path

from PIL import Image

COLUMNS = tuple("""
HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2
AST BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose
Lactate Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT
WBC Fibrinogen Platelets Age Gender Unit1 Unit2 HospAdmTime ICULOS
""".split())
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_HOURS = 2048


class InvalidInput(ValueError):
    pass


def clinical_matrix(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_HOURS:
        raise InvalidInput(f"Expected 1 to {MAX_HOURS} hourly rows.")
    matrix = []
    previous = None
    for row in rows:
        if not isinstance(row, dict) or row.keys() != set(COLUMNS):
            raise InvalidInput("Each row requires exactly the 40 PhysioNet fields.")
        values = []
        for key in COLUMNS:
            value = row[key]
            if value is None:
                values.append(math.nan)
            elif type(value) in (int, float) and abs(value) <= 3.4e38:
                values.append(float(value))
            else:
                raise InvalidInput(f"Expected a finite numeric value or null for {key}.")
        hour = values[-1]
        if not hour.is_integer() or not 1 <= hour <= 2**24 or (
            previous is not None and hour != previous + 1
        ):
            raise InvalidInput("ICULOS must be consecutive positive whole hours.")
        previous = hour
        matrix.append(values)
    return matrix


def decode_image(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise InvalidInput("Supply one PNG or JPEG upload up to 10 MiB.")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise InvalidInput("Expected a single frame up to 16 megapixels.")
            image.load()
            rgb = image.convert("RGB")
            rgb.info.clear()
            return rgb
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError, OverflowError) as exc:
        raise InvalidInput("Invalid or unsupported image.") from exc


class PredictionService:
    def __init__(self):
        from ml.inference.integrated_predictor import IntegratedPredictor
        self._engine = IntegratedPredictor()
        self._lock = threading.Lock()

    def predict(self, *, rows=None, image_bytes=None):
        if (rows is None) == (image_bytes is None):
            raise InvalidInput("Provide exactly one input. Fusion is disabled.")
        with self._lock:
            if rows is not None:
                result = self._engine.predict(clinical_features=clinical_matrix(rows))
            else:
                # File 39 supports paths. Never accept a caller-supplied path.
                with decode_image(image_bytes) as image, tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "image.png"
                    image.save(path, format="PNG")
                    result = self._engine.predict(image=path)
                    if str(tmp) in str(result):
                        raise RuntimeError("Unexpected path in image response.")
            if result.get("clinically_validated") is not False:
                raise RuntimeError("Unexpected validation status.")
            response = dict(result, research_only=True, fusion_enabled=False)
            return json.loads(json.dumps(response, allow_nan=False))


def self_test():
    import torch
    from ml.training.train_imaging import NIHChestXrayDataset
    from ml.data.clinical_splits import load_splits
    torch.set_num_threads(2)
    service = PredictionService()
    splits = load_splits()
    pid = str(splits.loc[splits.split == "validation", "patient_id"].iloc[0])
    path = Path("data/raw/physionet2019/training_setA") / (pid + ".psv")
    with path.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter="|")
        if reader.fieldnames != [*COLUMNS, "SepsisLabel"]:
            raise RuntimeError("PhysioNet schema mismatch.")
        rows = [{k: None if r[k].lower() == "nan" else float(r[k])
                 for k in reversed(COLUMNS)} for r in reader]
    result = service.predict(rows=rows)
    if not result["calibrated"] or len(result["result"]["hourly_probabilities"]) != len(rows):
        raise RuntimeError("Clinical response mismatch.")
    print("Clinical JSON passed. Hours", len(rows))
    ds = NIHChestXrayDataset(root_dir="data/raw/nih_chestxray14", split="train_val")
    path = Path(ds.image_paths[ds.data.iloc[0]["Image Index"]])
    response = service.predict(image_bytes=path.read_bytes())
    direct = service._engine.predict(image=path)
    if response["calibrated"] or response["result"] != json.loads(json.dumps(direct["result"])):
        raise RuntimeError("Image response mismatch.")
    print("Image upload and direct inference agree.")
    cases = [{}, {"rows": []}, {"rows": rows, "image_bytes": path.read_bytes()},
             {"rows": [dict(rows[0], SepsisLabel=0)]}, {"rows": [rows[0], rows[0]]},
             {"rows": [dict(rows[0], HR=math.inf)]}, {"image_bytes": str(path)},
             {"image_bytes": b""}, {"image_bytes": path.read_bytes()[:8]}]
    for kwargs in cases:
        try:
            service.predict(**kwargs)
        except InvalidInput:
            continue
        raise RuntimeError("Invalid input accepted.")
    print("Input rejection checks passed", len(cases))
    print("FILE 42 RESEARCH SERVICE CHECKS PASSED")


if __name__ == "__main__":
    self_test()
