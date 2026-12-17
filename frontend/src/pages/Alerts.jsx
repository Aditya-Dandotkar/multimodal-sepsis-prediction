import { useMemo, useState } from "react";

import { Link } from "react-router-dom";

import {
  Bell,
  BellOff,
  RefreshCw,
  AlertTriangle,
} from "lucide-react";

import { useApp } from "../context/AppContext";

import {
  formatDateTime,
  formatProbability,
} from "../services/api";

export default function Alerts() {
  const {
    alerts,
    patients,
    predictions,
    config,
    refreshData,
    loading,
  } = useApp();

  const [search, setSearch] = useState("");

  const patientMap = useMemo(() => {
    return new Map(
      patients.map((patient) => [
        patient.id,
        patient.reference,
      ])
    );
  }, [patients]);

  const predictionMap = useMemo(() => {
    return new Map(
      predictions.map((prediction) => [
        prediction.id,
        prediction,
      ])
    );
  }, [predictions]);

  const filteredAlerts = useMemo(() => {
    const query = search.trim().toLowerCase();

    return [...alerts]
      .filter((alert) => {
        const prediction = predictionMap.get(
          alert.prediction_id
        );

        const patientReference = patientMap.get(
          prediction?.patient_id
        );

        return (
          alert.message.toLowerCase().includes(query) ||
          String(alert.id).includes(query) ||
          String(alert.prediction_id).includes(query) ||
          (patientReference || "")
            .toLowerCase()
            .includes(query)
        );
      })
      .sort(
        (a, b) =>
          new Date(b.created_at) -
          new Date(a.created_at)
      );
  }, [alerts, search, patientMap, predictionMap]);

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Alerts</h1>

          <p>
            Review alerts recorded by the backend system.
          </p>
        </div>

        <button
          className="btn"
          onClick={refreshData}
          disabled={loading}
        >
          <RefreshCw size={17} />

          {loading ? "Refreshing..." : "Refresh Alerts"}
        </button>
      </div>

      {!config?.alerts_enabled && (
        <div className="notice">
          {config
            ? "Automatic alert generation is disabled in the backend."
            : "Automatic alert configuration is unavailable."}
          {" "}
          Existing alert records are shown below.
        </div>
      )}

      <div className="grid-two">
        <section className="card">
          <div className="stat-top">
            <span>Total Recorded Alerts</span>

            <div className="icon-box">
              <Bell size={22} />
            </div>
          </div>

          <div className="stat-value">
            {alerts.length}
          </div>
        </section>

        <section className="card">
          <div className="stat-top">
            <span>Alert Generation</span>

            <div className="icon-box">
              <AlertTriangle size={22} />
            </div>
          </div>

          <div className="space-top">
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
          </div>
        </section>
      </div>

      <section className="card">
        <div className="page-header">
          <h2>Alert History</h2>

          <input
            type="search"
            placeholder="Search alerts or patients"
            aria-label="Search alerts"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            style={{
              width: "270px",
              maxWidth: "100%",
            }}
          />
        </div>

        {filteredAlerts.length === 0 ? (
          <div className="empty-state">
            <BellOff size={44} color="#94a3b8" />

            <h3>
              {search
                ? "No matching alerts"
                : "No recorded alerts"}
            </h3>

            <p>
              {search
                ? "Try another search term."
                : "No alert records have been returned by the backend."}
            </p>
          </div>
        ) : (
          filteredAlerts.map((alert) => {
            const prediction = predictionMap.get(
              alert.prediction_id
            );

            const patientReference = patientMap.get(
              prediction?.patient_id
            );

            return (
              <article
                className="alert-item"
                key={alert.id}
              >
                <div className="page-header">
                  <h3>
                    Alert #{alert.id}
                  </h3>

                  <span className="muted">
                    {formatDateTime(alert.created_at)}
                  </span>
                </div>

                <strong>{alert.message}</strong>

                <div className="space-top">
                  <p>
                    Patient{" "}
                    {patientReference ||
                      prediction?.patient_id ||
                      "Unavailable"}
                  </p>

                  <p>
                    Prediction #{alert.prediction_id}
                  </p>

                  {prediction && (
                    <p>
                      Model probability{" "}
                      {formatProbability(
                        prediction.probability
                      )}
                    </p>
                  )}
                </div>

                {prediction && (
                  <Link
                    to={`/risk-analysis?patient=${prediction.patient_id}`}
                    className="btn btn-small space-top"
                  >
                    View Patient Analysis
                  </Link>
                )}
              </article>
            );
          })
        )}
      </section>
    </>
  );
}