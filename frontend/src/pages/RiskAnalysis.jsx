import { useMemo, useState } from "react";

import {
  Link,
  useSearchParams,
} from "react-router-dom";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import {
  TrendingUp,
  BrainCircuit,
} from "lucide-react";

import { useApp } from "../context/AppContext";

import {
  formatProbability,
  formatDateTime,
} from "../services/api";

export default function RiskAnalysis() {
  const {
    patients,
    predictions,
  } = useApp();

  const [searchParams] = useSearchParams();

  const [patientId, setPatientId] = useState(
    searchParams.get("patient") || ""
  );

  const [selectedPredictionId, setSelectedPredictionId] =
    useState(null);

  const patientMap = new Map(
    patients.map((patient) => [
      patient.id,
      patient.reference,
    ])
  );

  const filteredPredictions = useMemo(() => {
    const records = patientId
      ? predictions.filter(
          (prediction) =>
            prediction.patient_id === Number(patientId)
        )
      : [...predictions];

    return records.sort(
      (a, b) =>
        new Date(b.prediction_time) -
        new Date(a.prediction_time)
    );
  }, [patientId, predictions]);

  const latestPrediction = filteredPredictions[0];

  const selectedPrediction =
    filteredPredictions.find(
      (prediction) =>
        prediction.id === selectedPredictionId
    ) || latestPrediction;

  const chartData = useMemo(() => {
    if (!patientId) {
      return [];
    }

    return [...filteredPredictions]
      .reverse()
      .map((prediction) => ({
        time: new Date(
          prediction.prediction_time
        ).getTime(),

        probability: Number(
          (prediction.probability * 100).toFixed(2)
        ),

        model: prediction.model_version,
      }));
  }, [filteredPredictions, patientId]);

  const modelVersions = new Set(
    filteredPredictions.map(
      (prediction) => prediction.model_version
    )
  );

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Risk Analysis</h1>

          <p>
            Review prediction history and model explanations.
          </p>
        </div>

        <Link
          to={
            patientId
              ? `/prediction?patient=${patientId}`
              : "/prediction"
          }
          className="btn"
        >
          <BrainCircuit size={18} />

          New Prediction
        </Link>
      </div>

      <section className="card">
        <div className="form-group">
          <label htmlFor="patientFilter">
            Select Patient
          </label>

          <select
            id="patientFilter"
            value={patientId}
            onChange={(event) => {
              setPatientId(event.target.value);
              setSelectedPredictionId(null);
            }}
          >
            <option value="">All Patients</option>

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
      </section>

      {filteredPredictions.length === 0 ? (
        <section className="card">
          <div className="empty-state">
            <TrendingUp size={42} color="#94a3b8" />

            <h3>No Prediction History</h3>

            <p>
              No predictions are available for this selection.
            </p>
          </div>
        </section>
      ) : (
        <>
          {patientId && (
            <>
              <div className="grid-two">
                <section className="card">
                  <h2>Latest Model Probability</h2>

                  <div className="risk-score">
                    {formatProbability(
                      latestPrediction.probability
                    )}
                  </div>

                  <div className="risk-track">
                    <div
                      className="risk-fill"
                      style={{
                        width: `${
                          latestPrediction.probability * 100
                        }%`,
                      }}
                    />
                  </div>

                  <p>
                    {formatDateTime(
                      latestPrediction.prediction_time
                    )}
                  </p>
                </section>

                <section className="card">
                  <h2>Patient Summary</h2>

                  <table>
                    <tbody>
                      <tr>
                        <td>Patient Reference</td>

                        <td>
                          {patientMap.get(Number(patientId)) ||
                            patientId}
                        </td>
                      </tr>

                      <tr>
                        <td>Total Predictions</td>

                        <td>{filteredPredictions.length}</td>
                      </tr>

                      <tr>
                        <td>Latest Model</td>

                        <td>
                          {latestPrediction.model_version}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </section>
              </div>

              <section className="card">
                <h2>Prediction Trend</h2>

                {modelVersions.size > 1 && (
                  <div className="notice">
                    These predictions use different model
                    versions. Their probabilities may not be
                    directly comparable.
                  </div>
                )}

                <ResponsiveContainer
                  width="100%"
                  height={320}
                >
                  <LineChart
                    data={chartData}
                    margin={{
                      top: 15,
                      right: 20,
                      left: 0,
                      bottom: 10,
                    }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      vertical={false}
                    />

                    <XAxis
                      dataKey="time"
                      type="number"
                      domain={["dataMin", "dataMax"]}
                      tickFormatter={(time) =>
                        new Date(time).toLocaleString(
                          "en-IN",
                          {
                            day: "2-digit",
                            month: "short",
                            hour: "2-digit",
                            minute: "2-digit",
                          }
                        )
                      }
                      tick={{ fontSize: 11 }}
                      minTickGap={35}
                    />

                    <YAxis
                      domain={[0, 100]}
                      tickFormatter={(value) => `${value}%`}
                    />

                    <Tooltip
                      labelFormatter={(value) =>
                        formatDateTime(value)
                      }
                      formatter={(value) => [
                        `${value}%`,
                        "Model probability",
                      ]}
                    />

                    <Line
                      type="linear"
                      dataKey="probability"
                      stroke="#0f766e"
                      strokeWidth={3}
                      dot={{
                        r: 5,
                        fill: "#0f766e",
                      }}
                      activeDot={{ r: 7 }}
                    />
                  </LineChart>
                </ResponsiveContainer>

                <p className="muted">
                  Each point represents a recorded model output.
                </p>
              </section>
            </>
          )}

          {!patientId && (
            <div className="notice">
              Select an individual patient to view their
              probability trend.
            </div>
          )}

          <section className="card">
            <div className="page-header">
              <h2>Prediction History</h2>

              <span className="badge badge-blue">
                {filteredPredictions.length} Records
              </span>
            </div>

            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Patient</th>
                    <th>Probability</th>
                    <th>Model</th>
                    <th>Date and Time</th>
                    <th>Explanation</th>
                  </tr>
                </thead>

                <tbody>
                  {filteredPredictions.map((prediction) => (
                    <tr key={prediction.id}>
                      <td>#{prediction.id}</td>

                      <td>
                        {patientMap.get(
                          prediction.patient_id
                        ) ?? prediction.patient_id}
                      </td>

                      <td>
                        <span className="badge badge-blue">
                          {formatProbability(
                            prediction.probability
                          )}
                        </span>
                      </td>

                      <td>{prediction.model_version}</td>

                      <td>
                        {formatDateTime(
                          prediction.prediction_time
                        )}
                      </td>

                      <td>
                        <button
                          className="btn btn-secondary btn-small"
                          onClick={() =>
                            setSelectedPredictionId(
                              prediction.id
                            )
                          }
                        >
                          View
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {selectedPrediction && (
            <section className="card">
              <h2>
                Explainable AI — Prediction #
                {selectedPrediction.id}
              </h2>

              <p className="space-bottom">
                Model version{" "}
                {selectedPrediction.model_version}
              </p>

              {selectedPrediction.explanation ? (
                <pre className="explanation">
                  {JSON.stringify(
                    selectedPrediction.explanation,
                    null,
                    2
                  )}
                </pre>
              ) : (
                <div className="empty-state">
                  No explanation is available for this
                  prediction. SHAP and Grad-CAM outputs require
                  the backend explainability pipeline.
                </div>
              )}
            </section>
          )}
        </>
      )}
    </>
  );
}