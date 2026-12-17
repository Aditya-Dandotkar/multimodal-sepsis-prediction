import {
  createContext,
  useCallback,
  useContext,
  useRef,
  useState,
} from "react";

import {
  setAccessToken,
  verifyToken,
  checkHealth,
  getConfig,
  getPatients,
  getPredictions,
  getAlerts,
  getErrorMessage,
} from "../services/api";

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [authenticated, setAuthenticated] = useState(false);

  const [patients, setPatients] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [alerts, setAlerts] = useState([]);

  const [config, setConfig] = useState(null);

  const [backendOnline, setBackendOnline] = useState(null);

  const [loading, setLoading] = useState(false);
  const [authLoading, setAuthLoading] = useState(false);

  const [error, setError] = useState("");
  const [authError, setAuthError] = useState("");

  const [lastUpdated, setLastUpdated] = useState(null);

  const sessionRef = useRef(0);
  const requestRef = useRef(0);

  const logout = useCallback(() => {
    sessionRef.current += 1;
    requestRef.current += 1;

    setAccessToken("");

    setAuthenticated(false);

    setPatients([]);
    setPredictions([]);
    setAlerts([]);

    setConfig(null);
    setBackendOnline(null);

    setLoading(false);
    setError("");
    setAuthError("");
    setLastUpdated(null);
  }, []);

  const refreshData = useCallback(async () => {
    const session = sessionRef.current;
    const request = ++requestRef.current;

    setLoading(true);
    setError("");

    try {
      await checkHealth();

      if (
        session !== sessionRef.current ||
        request !== requestRef.current
      ) {
        return;
      }

      setBackendOnline(true);

      const [
        configData,
        patientData,
        predictionData,
        alertData,
      ] = await Promise.all([
        getConfig(),
        getPatients(),
        getPredictions(),
        getAlerts(),
      ]);

      if (
        session !== sessionRef.current ||
        request !== requestRef.current
      ) {
        return;
      }

      setConfig(configData);

      setPatients(patientData);
      setPredictions(predictionData);
      setAlerts(alertData);

      setLastUpdated(new Date());
    } catch (err) {
      if (
        session !== sessionRef.current ||
        request !== requestRef.current
      ) {
        return;
      }

      if (err.response?.status === 401) {
        logout();
        setAuthError("Authentication failed. Please sign in again.");

        return;
      }

      if (!err.response || err.response.status === 502) {
        setBackendOnline(false);
      }

      setConfig(null);

      setError(getErrorMessage(err));
    } finally {
      if (
        session === sessionRef.current &&
        request === requestRef.current
      ) {
        setLoading(false);
      }
    }
  }, [logout]);

  const login = async (token) => {
    setAuthLoading(true);
    setAuthError("");

    try {
      setAccessToken(token.trim());

      await verifyToken();

      sessionRef.current += 1;

      setAuthenticated(true);

      await refreshData();
    } catch (err) {
      setAccessToken("");

      setAuthenticated(false);

      setAuthError(getErrorMessage(err));
    } finally {
      setAuthLoading(false);
    }
  };

  const value = {
    authenticated,
    patients,
    predictions,
    alerts,
    config,
    backendOnline,
    loading,
    authLoading,
    error,
    authError,
    lastUpdated,
    login,
    logout,
    refreshData,
    clearError: () => setError(""),
  };

  return (
    <AppContext.Provider value={value}>
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  const context = useContext(AppContext);

  if (!context) {
    throw new Error("useApp must be used inside AppProvider.");
  }

  return context;
}