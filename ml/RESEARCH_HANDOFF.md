# ML research handoff | ml-v0.3.0

## Scope

The clinical LSTM estimates the hourly PhysioNet label. DenseNet121 scores 14
NIH chest findings independently. No patient linkage exists between these
cohorts. Fusion is disabled and no joint score has been trained or evaluated.
These results support a research demonstration only. Keep clinical alerts off.

## Backend integration

Start from the repository root with requirements-ml.txt installed. Create one
service per worker at startup. Run synchronous inference outside the async
event loop. Keep authentication and enforce upload limits before parsing.
Do not log patient inputs or expose local paths or exception traces.

```python
from ml.inference.prediction_service import PredictionService, InvalidInput, COLUMNS

service = PredictionService()

def score_icu(hourly_rows):
    return service.predict(rows=hourly_rows)

def score_xray(upload_bytes):
    return service.predict(image_bytes=upload_bytes)
```

Use separate requests. Map InvalidInput to HTTP 422. Provide 1 to 2048 hourly
JSON objects with exactly the 40 keys in COLUMNS, using PhysioNet units and
null for missing values. ICULOS must be consecutive positive integer hours.
EtCO2 is masked. Exclude SepsisLabel and identifiers. Images must be single
frame PNG or JPEG bytes up to 10 MiB and 16 megapixels. Reject mixed inputs.

Responses include task, calibrated, result, research_only=true,
clinically_validated=false and fusion_enabled=false. Clinical responses include
threshold and above_research_threshold. Read result.latest_probability and
result.hourly_probabilities. X-ray outputs are uncalibrated finding scores.
No HTTP routes are installed by this release.

## Local dependencies and checks

Keep data and artifacts outside Git. Preserve the original relative paths
for artifacts/models/clinical_lstm/decision/thresholds.json and the model,
preprocessing and calibrator paths it references. Also provide both
artifacts/models/imaging/full/best_imaging_model.pt and
artifacts/metrics/imaging_test/20261219_162644_887116/imaging_research.pt.
Use approved private storage for backups. The Git tag alone cannot restore
inference. Smoke tests also require the local datasets and split manifest.

```powershell
python -m unittest discover -s ml/tests -p "test_*.py"
python -m ml.inference.prediction_service
```

## Recorded results and limitations

Set A used 14,235 training, 3,050 validation and 3,051 calibration patients.
Validation selected epoch 5 and thresholds. Keep decisions frozen on Set B.

Set B included 20,000 records and 761,995 hours with 10,780 positive hours.
Local hashes were recorded without official checksum confirmation.

| Hourly model | AUROC | Average precision |
| --- | ---: | ---: |
| Logistic regression | 0.7121 | 0.0558 |
| LSTM | 0.7873 | 0.0666 |

Calibrated LSTM Brier score was 0.01379. At the frozen primary threshold
0.017093210518970416, sensitivity was 64.48%, specificity 78.19% and
precision 4.07%. Hourly discrimination does not establish timely warning.

Exploratory first crossing analysis inferred onset six hours after the first
positive label and excluded 223 first-row positives. Of 919 eligible records,
792 first crossed more than six hours before inferred onset, 34 crossed
one to six hours before, 20 at or after and 73 never crossed. Median lead
time was three hours only among the 34 timely crossings. Later crossings
were ignored. 13,344 of 18,858 negative records crossed at least once.

The NIH subset used 3,183 training, 849 validation and 967 test images.
Epoch 3 achieved test macro AUROC 0.6417, macro AP 0.1368 and macro
sensitivity 0.1532. Four findings had no positive predictions at the tested
cutoff. Interpret results cautiously, especially for rare findings.

The clinical explanation allocates logit contributions across eight processed
hour groups using eight training references. The independent effusion
Grad-CAM example has no localization validation.
