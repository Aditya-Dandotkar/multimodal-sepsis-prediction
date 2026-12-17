import { useState } from "react";

import {
  Link,
  useSearchParams,
} from "react-router-dom";

import {
  BrainCircuit,
  Activity,
  ScanLine,
  RotateCcw,
} from "lucide-react";

import { useApp } from "../context/AppContext";

import {
  createPrediction,
  getErrorMessage,
  formatProbability,
  formatDateTime,
} from "../services/api";

import ErrorMessage from "../components/ErrorMessage";

const clinicalFields = [
  {
    name: "heart_rate",
    label: "Heart Rate",
    unit: "bpm",
  },
  {
    name: "respiratory_rate",
    label: "Respiratory Rate",
    unit: "breaths/min",
  },
  {
    name: "temperature",
    label: "Temperature",
    unit: "°C",
  },
  {
    name: "spo2",
    label: "Oxygen Saturation",
    unit: "%",
  },
  {
    name: "systolic_bp",
    label: "Systolic Blood Pressure",
    unit: "mmHg",
  },
  {
    name: "diastolic_bp",
    label: "Diastolic Blood Pressure",
    unit: "mmHg",
  },
  {
    name: "map",
    label: "Mean Arterial Pressure",
    unit: "mmHg",
  },
  {
    name: "wbc",
    label: "White Blood Cell Count",
    unit: "10³/µL",
  },
  {
    name: "lactate",
    label: "Lactate",
    unit: "mmol/L",
  },
  {
    name: "creatinine",
    label: "Creatinine",
    unit: "mg/dL",
  },
  {
    name: "platelets",
    label: "Platelet Count",
    unit: "10³/µL",
  },
  {
    name: "glucose",
    label: "Glucose",
    unit: "mg/dL",
  },
];

function emptyFeatures() {
  return Object.fromEntries(
    clinicalFields.map((field) => [field.name, ""])
  );
}

function currentLocalTime() {
  const date = new Date();

  const offset = date.getTimezoneOffset() * 60000;

  return new Date(date.getTime() - offset)
    .toISOString()
    .slice(0, 16);
}

export default function Prediction() {
  const {
    patients,
    config,
    refreshData,
  } = useApp();

  const [searchParams] = useSearchParams();

  const [patientId, setPatientId] = useState(
    searchParams.get("patient") || ""
  );

  const [features, setFeatures] = useState(emptyFeatures);

  const [imageReference, setImageReference] = useState("");

  const [predictionTime, setPredictionTime] = useState(
    currentLocalTime
  );

  const [result, setResult] = useState(null);

  const [submitting, setSubmitting] = useState(false);

  const [error, setError] = useState("");

  const selectedPatient = patients.find(
    (patient) => patient.id === Number(patientId)
  );

  const handleFeatureChange = (event) => {
    const { name, value } = event.target;

    setFeatures((previous) => ({
      ...previous,
      [name]: value,
    }));

    setResult(null);
  };

  const handlePatientChange = (event) => {
    setPatientId(event.target.value);
    setFeatures(emptyFeatures());
    setImageReference("");
    setPredictionTime(currentLocalTime());
    setResult(null);
    setError("");
  };

  const handleReset = () => {
    setPatientId("");
    setFeatures(emptyFeatures());
    setImageReference("");
    setPredictionTime(currentLocalTime());
    setResult(null);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    setError("");
    setResult(null);

    if (!selectedPatient) {
      setError("Select a registered patient.");
      return;
    }

    if (!config?.model_configured) {
      setError("A trained prediction model is not connected.");
      return;
    }

    if (!imageReference.trim()) {
      setError("Enter a chest X-ray reference.");
      return;
    }

    const timestamp = new Date(predictionTime);

    if (Number.isNaN(timestamp.getTime())) {
      setError("Enter a valid prediction timestamp.");
      return;
    }

    const clinicalFeatures = {};

    for (const [name, value] of Object.entries(features)) {
      if (value.trim() === "") {
        clinicalFeatures[name] = null;
        continue;
      }

      const numericValue = Number(value);

      if (!Number.isFinite(numericValue)) {
        setError(`Invalid numeric value for ${name}.`);
        return;
      }

      clinicalFeatures[name] = numericValue;
    }

    const hasMeasurements = Object.values(
      clinicalFeatures
    ).some((value) => value !== null);

    if (!hasMeasurements) {
      setError("Enter at least one clinical measurement.");
      return;
    }

    const payload = {
      patient_id: Number(patientId),

      prediction_time: timestamp.toISOString(),

      clinical_features: clinicalFeatures,

      image_reference: imageReference.trim(),
    };

    setSubmitting(true);

    try {
      const response = await createPrediction(payload);

      setResult(response);

      await refreshData();
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Sepsis Prediction</h1>

          <p>
            Combine ICU clinical measurements and chest X-ray
            information.
          </p>
        </div>

        <span className="badge badge-blue">
          Multimodal Inference
        </span>
      </div>

      {!config?.model_configured && (
        <div className="notice">
          Prediction is unavailable until a trained model is
          connected to the backend. You can still review the
          input form.
        </div>
      )}

      {patients.length === 0 && (
        <div className="notice">
          Register a patient before submitting a prediction.{" "}

          <Link to="/patients">
            <strong>Register patient</strong>
          </Link>
        </div>
      )}

      <ErrorMessage
        message={error}
        onDismiss={() => setError("")}
      />

      <form onSubmit={handleSubmit}>
        <fieldset
          disabled={submitting}
          style={{ border: 0, minWidth: 0 }}
        >
          <section className="card">
            <h2>1. Patient Information</h2>

            <div className="form-grid">
              <div className="form-group">
                <label htmlFor="patient">
                  Select Patient
                </label>

                <select
                  id="patient"
                  value={patientId}
                  onChange={handlePatientChange}
                  required
                >
                  <option value="">
                    Choose a patient
                  </option>

                  {patients.map((patient) => (
                    <option
                      key={patient.id}
                      value={patient.id}
                    >
                      {patient.reference} — ID {patient.id}
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="patientAge">
                  Patient Age
                </label>

                <input
                  id="patientAge"
                  value={selectedPatient?.age ?? ""}
                  placeholder="Select a patient"
                  readOnly
                />
              </div>

              <div className="form-group">
                <label htmlFor="predictionTime">
                  Prediction Time (Local)
                </label>

                <input
                  id="predictionTime"
                  type="datetime-local"
                  value={predictionTime}
                  onChange={(event) => {
                    setPredictionTime(event.target.value);
                    setResult(null);
                  }}
                  required
                />
              </div>
            </div>

            <p className="muted">
              Use only measurements and imaging available by
              the selected prediction time.
            </p>
          </section>

          <section className="card">
            <div className="actions space-bottom">
              <Activity size={22} color="#0f766e" />

              <h3>2. ICU Clinical Features</h3>
            </div>

            <p className="space-bottom">
              Leave unavailable measurements blank. Missing
              values will be submitted as null.
            </p>

            <div className="form-grid">
              {clinicalFields.map((field) => (
                <div
                  className="form-group"
                  key={field.name}
                >
                  <label htmlFor={field.name}>
                    {field.label} ({field.unit})
                  </label>

                  <input
                    id={field.name}
                    name={field.name}
                    type="number"
                    step="any"
                    placeholder="Enter measurement"
                    value={features[field.name]}
                    onChange={handleFeatureChange}
                  />
                </div>
              ))}
            </div>
          </section>

          <section className="card">
            <div className="actions space-bottom">
              <ScanLine size={22} color="#0f766e" />

              <h3>3. Chest X-ray Information</h3>
            </div>

            <div className="form-group">
              <label htmlFor="imageReference">
                Chest X-ray Reference
              </label>

              <input
                id="imageReference"
                type="text"
                placeholder="Example: CXR-STUDY-001"
                maxLength={200}
                value={imageReference}
                onChange={(event) => {
                  setImageReference(event.target.value);
                  setResult(null);
                }}
                required
              />

              <span className="muted">
                Enter an image identifier recognized by the
                backend imaging pipeline. Direct file upload
                is not supported by the current API.
              </span>
            </div>
          </section>

          <div className="actions space-bottom">
            <button
              type="submit"
              className="btn"
              disabled={
                submitting ||
                !config?.model_configured ||
                !selectedPatient
              }
            >
              <BrainCircuit size={19} />

              {submitting
                ? "Processing prediction..."
                : "Run Prediction"}
            </button>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleReset}
            >
              <RotateCcw size={17} />

              Reset Form
            </button>
          </div>
        </fieldset>
      </form>

      {result && (
        <section className="card">
          <h2>Prediction Result</h2>

          <div className="success-box">
            Prediction #{result.id} completed successfully.
          </div>

          <p>Model-reported sepsis probability</p>

          <div className="risk-score">
            {formatProbability(result.probability)}
          </div>

          <div
            className="risk-track"
            role="meter"
            aria-label="Model probability"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={result.probability * 100}
          >
            <div
              className="risk-fill"
              style={{
                width: `${result.probability * 100}%`,
              }}
            />
          </div>

          <div className="table-wrapper">
            <table>
              <tbody>
                <tr>
                  <td>Patient ID</td>
                  <td>{result.patient_id}</td>
                </tr>

                <tr>
                  <td>Model Version</td>
                  <td>{result.model_version}</td>
                </tr>

                <tr>
                  <td>Prediction Time</td>

                  <td>
                    {formatDateTime(result.prediction_time)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <h3 className="space-top">
            Model Explanation
          </h3>

          {result.explanation ? (
            <pre className="explanation space-top">
              {JSON.stringify(result.explanation, null, 2)}
            </pre>
          ) : (
            <p className="space-top">
              No explanation was returned by the model.
            </p>
          )}

          <Link
            to={`/risk-analysis?patient=${result.patient_id}`}
            className="btn space-top"
          >
            View Risk Analysis
          </Link>
        </section>
      )}
    </>
  );
}