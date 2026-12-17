import { Link } from "react-router-dom";

import {
  Users,
  Activity,
  Bell,
  BrainCircuit,
  Plus,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import { useApp } from "../context/AppContext";

import {
  formatProbability,
  formatDateTime,
} from "../services/api";

export default function Dashboard() {
  const {
    patients,
    predictions,
    alerts,
    config,
  } = useApp();

  const patientMap = new Map(
    patients.map((patient) => [
      patient.id,
      patient.reference,
    ])
  );

  const assessedPatients = new Set(
    predictions.map((prediction) => prediction.patient_id)
  ).size;

  const stats = [
    {
      title: "Registered Patients",
      value: patients.length,
      icon: Users,
    },
    {
      title: "Total Predictions",
      value: predictions.length,
      icon: BrainCircuit,
    },
    {
      title: "Patients Assessed",
      value: assessedPatients,
      icon: Activity,
    },
    {
      title: "Recorded Alerts",
      value: alerts.length,
      icon: Bell,
    },
  ];

  const distribution = [
    { range: "0–20%", count: 0 },
    { range: "20–40%", count: 0 },
    { range: "40–60%", count: 0 },
    { range: "60–80%", count: 0 },
    { range: "80–100%", count: 0 },
  ];

  predictions.forEach((prediction) => {
    const probability = prediction.probability;

    if (
      Number.isFinite(probability) &&
      probability >= 0 &&
      probability <= 1
    ) {
      const index = Math.min(
        Math.floor(probability * 5),
        4
      );

      distribution[index].count += 1;
    }
  });

  const recentPredictions = [...predictions]
    .sort(
      (a, b) =>
        new Date(b.prediction_time) -
        new Date(a.prediction_time)
    )
    .slice(0, 5);

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Dashboard</h1>

          <p>
            Overview of patient records and model predictions.
          </p>
        </div>

        <Link to="/patients" className="btn">
          <Plus size={18} />

          Register Patient
        </Link>
      </div>

      <div className="stats-grid">
        {stats.map((stat) => {
          const Icon = stat.icon;

          return (
            <div className="stat-card" key={stat.title}>
              <div className="stat-top">
                <span>{stat.title}</span>

                <div className="icon-box">
                  <Icon size={22} />
                </div>
              </div>

              <div className="stat-value">
                {stat.value}
              </div>
            </div>
          );
        })}
      </div>

      <div className="grid-two">
        <section className="card">
          <h2>Prediction Distribution</h2>

          {predictions.length === 0 ? (
            <div className="empty-state">
              No predictions available yet.
            </div>
          ) : (
            <>
              <ResponsiveContainer
                width="100%"
                height={280}
              >
                <BarChart data={distribution}>
                  <CartesianGrid
                    strokeDasharray="3 3"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="range"
                    tick={{ fontSize: 11 }}
                  />

                  <YAxis allowDecimals={false} />

                  <Tooltip />

                  <Bar
                    dataKey="count"
                    name="Predictions"
                    fill="#0f766e"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>

              <p className="muted">
                Probability intervals are used for visualization
                only.
              </p>
            </>
          )}
        </section>

        <section className="card">
          <h2>System Configuration</h2>

          <div className="table-wrapper">
            <table>
              <tbody>
                <tr>
                  <td>Application Mode</td>

                  <td>
                    <span className="badge badge-blue">
                      Research
                    </span>
                  </td>
                </tr>

                <tr>
                  <td>Prediction Model</td>

                  <td>
                    <span
                      className={`badge ${
                        config?.model_configured
                          ? "badge-success"
                          : "badge-warning"
                      }`}
                    >
                      {config?.model_configured
                        ? "Configured"
                        : config
                          ? "Pending"
                          : "Unknown"}
                    </span>
                  </td>
                </tr>

                <tr>
                  <td>Automatic Alerts</td>

                  <td>
                    <span
                      className={`badge ${
                        config?.alerts_enabled
                          ? "badge-success"
                          : "badge-warning"
                      }`}
                    >
                      {config?.alerts_enabled
                        ? "Enabled"
                        : config
                          ? "Disabled"
                          : "Unknown"}
                    </span>
                  </td>
                </tr>

                <tr>
                  <td>Clinical Input</td>
                  <td>ICU Features</td>
                </tr>

                <tr>
                  <td>Imaging Input</td>
                  <td>Chest X-ray Reference</td>
                </tr>
              </tbody>
            </table>
          </div>

          <Link
            to="/prediction"
            className="btn space-top"
          >
            <BrainCircuit size={18} />

            Open Prediction
          </Link>
        </section>
      </div>

      <section className="card">
        <div className="page-header">
          <h2>Recent Predictions</h2>

          <Link
            to="/risk-analysis"
            className="btn btn-secondary btn-small"
          >
            View All
          </Link>
        </div>

        {recentPredictions.length === 0 ? (
          <div className="empty-state">
            No prediction records found.
          </div>
        ) : (
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Prediction ID</th>
                  <th>Patient</th>
                  <th>Probability</th>
                  <th>Model Version</th>
                  <th>Prediction Time</th>
                </tr>
              </thead>

              <tbody>
                {recentPredictions.map((prediction) => (
                  <tr key={prediction.id}>
                    <td>#{prediction.id}</td>

                    <td>
                      {patientMap.get(prediction.patient_id) ??
                        `Patient ${prediction.patient_id}`}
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
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}