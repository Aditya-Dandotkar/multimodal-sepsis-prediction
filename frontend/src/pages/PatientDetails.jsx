import { useState } from "react";
import { Link } from "react-router-dom";

import {
  UserPlus,
  Search,
  BrainCircuit,
  ChartNoAxesCombined,
} from "lucide-react";

import { useApp } from "../context/AppContext";

import {
  createPatient,
  getErrorMessage,
} from "../services/api";

import ErrorMessage from "../components/ErrorMessage";

export default function PatientDetails() {
  const {
    patients,
    predictions,
    refreshData,
  } = useApp();

  const [form, setForm] = useState({
    reference: "",
    age: "",
  });

  const [search, setSearch] = useState("");

  const [submitting, setSubmitting] = useState(false);

  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    setError("");
    setSuccess("");

    const reference = form.reference.trim();
    const age = Number(form.age);

    if (!reference) {
      setError("Patient reference is required.");
      return;
    }

    if (!Number.isInteger(age) || age < 18 || age > 120) {
      setError("Patient age must be between 18 and 120.");
      return;
    }

    setSubmitting(true);

    try {
      const patient = await createPatient({
        reference,
        age,
      });

      setSuccess(
        `Patient ${patient.reference} registered successfully.`
      );

      setForm({
        reference: "",
        age: "",
      });

      await refreshData();
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  const query = search.trim().toLowerCase();

  const filteredPatients = patients.filter((patient) => {
    return (
      patient.reference.toLowerCase().includes(query) ||
      String(patient.id).includes(query)
    );
  });

  const predictionCounts = new Map();

  predictions.forEach((prediction) => {
    const id = prediction.patient_id;

    predictionCounts.set(
      id,
      (predictionCounts.get(id) || 0) + 1
    );
  });

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Patient Details</h1>

          <p>
            Register and manage research patient records.
          </p>
        </div>

        <span className="badge badge-blue">
          {patients.length} Patients
        </span>
      </div>

      <section className="card">
        <h2>Register New Patient</h2>

        <ErrorMessage
          message={error}
          onDismiss={() => setError("")}
        />

        {success && (
          <div className="success-box" role="status">
            {success}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            <div className="form-group">
              <label htmlFor="reference">
                Patient Reference
              </label>

              <input
                id="reference"
                name="reference"
                type="text"
                placeholder="Example: ICU-001"
                value={form.reference}
                onChange={handleChange}
                maxLength={100}
                required
              />

              <span className="muted">
                Use a de-identified research ID.
              </span>
            </div>

            <div className="form-group">
              <label htmlFor="age">Age</label>

              <input
                id="age"
                name="age"
                type="number"
                placeholder="Enter age in years"
                min="18"
                max="120"
                step="1"
                value={form.age}
                onChange={handleChange}
                required
              />
            </div>
          </div>

          <button
            type="submit"
            className="btn"
            disabled={submitting}
          >
            <UserPlus size={18} />

            {submitting ? "Registering..." : "Register Patient"}
          </button>
        </form>
      </section>

      <section className="card">
        <div className="page-header">
          <h2>Registered Patients</h2>

          <div className="actions">
            <Search size={18} color="#64748b" />

            <input
              type="search"
              placeholder="Search by reference or ID"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              aria-label="Search patients"
              style={{ width: "230px", maxWidth: "100%" }}
            />
          </div>
        </div>

        {filteredPatients.length === 0 ? (
          <div className="empty-state">
            {search
              ? "No matching patients found."
              : "No patients registered yet."}
          </div>
        ) : (
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Patient ID</th>
                  <th>Reference</th>
                  <th>Age</th>
                  <th>Predictions</th>
                  <th>Actions</th>
                </tr>
              </thead>

              <tbody>
                {filteredPatients.map((patient) => (
                  <tr key={patient.id}>
                    <td>#{patient.id}</td>

                    <td>
                      <strong>{patient.reference}</strong>
                    </td>

                    <td>{patient.age} years</td>

                    <td>
                      {predictionCounts.get(patient.id) || 0}
                    </td>

                    <td>
                      <div className="actions">
                        <Link
                          to={`/prediction?patient=${patient.id}`}
                          className="btn btn-small"
                        >
                          <BrainCircuit size={15} />

                          Predict
                        </Link>

                        <Link
                          to={`/risk-analysis?patient=${patient.id}`}
                          className="btn btn-secondary btn-small"
                        >
                          <ChartNoAxesCombined size={15} />

                          History
                        </Link>
                      </div>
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