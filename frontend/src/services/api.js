import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
  timeout: 30000,

  headers: {
    "Content-Type": "application/json",
  },
});

let accessToken = "";

export function setAccessToken(token) {
  accessToken = token;
}

api.interceptors.request.use((config) => {
  if (accessToken) {
    config.headers.Authorization = `Bearer ${accessToken}`;
  }

  return config;
});

export function getErrorMessage(error) {
  const detail = error.response?.data?.detail;

  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = item.loc?.slice(1).join(".");

        return field ? `${field}: ${item.msg}` : item.msg;
      })
      .join(" | ");
  }

  if (typeof detail === "string") {
    return detail;
  }

  if (error.code === "ECONNABORTED") {
    return "The backend request timed out.";
  }

  if (!error.response && error.request) {
    return "Unable to connect to the backend. Check whether FastAPI is running.";
  }

  return error.message || "An unexpected error occurred.";
}

// Retrieve all available pages from the backend.

async function getAllRecords(endpoint) {
  const records = [];

  let offset = 0;

  const limit = 100;

  while (true) {
    const response = await api.get(endpoint, {
      params: {
        offset,
        limit,
      },
    });

    const data = response.data;

    if (!Array.isArray(data)) {
      throw new Error("Unexpected response from the server.");
    }

    records.push(...data);

    if (data.length < limit) {
      break;
    }

    offset += limit;
  }

  return records;
}

// Authentication

export async function verifyToken() {
  const response = await api.get("/auth/verify");

  return response.data;
}

// Backend health

export async function checkHealth() {
  const response = await api.get("/health");

  return response.data;
}

// Application configuration

export async function getConfig() {
  const response = await api.get("/config");

  return response.data;
}

// Patient APIs

export async function getPatients() {
  return getAllRecords("/patients");
}

export async function getPatientById(patientId) {
  const response = await api.get(`/patients/${patientId}`);

  return response.data;
}

export async function createPatient(patientData) {
  const response = await api.post("/patients", patientData);

  return response.data;
}

// Prediction APIs

export async function getPredictions() {
  return getAllRecords("/predictions");
}

export async function createPrediction(predictionData) {
  const response = await api.post(
    "/predictions",
    predictionData,
    {
      timeout: 120000,
    }
  );

  return response.data;
}

// Alert APIs

export async function getAlerts() {
  return getAllRecords("/alerts");
}

// Utility functions

export function formatProbability(probability) {
  if (
    typeof probability !== "number" ||
    !Number.isFinite(probability) ||
    probability < 0 ||
    probability > 1
  ) {
    return "Unavailable";
  }

  return `${(probability * 100).toFixed(2)}%`;
}

export function formatDateTime(value) {
  if (!value) {
    return "Unavailable";
  }

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Invalid date";
  }

  return date.toLocaleString("en-IN");
}

export default api;