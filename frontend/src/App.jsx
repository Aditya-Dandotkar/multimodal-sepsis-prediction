import { useState } from "react";

import {
  Routes,
  Route,
  NavLink,
  Navigate,
} from "react-router-dom";

import {
  Activity,
  LayoutDashboard,
  Users,
  BrainCircuit,
  ChartNoAxesCombined,
  Bell,
  LogOut,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";

import { useApp } from "./context/AppContext";

import Dashboard from "./pages/Dashboard";
import PatientDetails from "./pages/PatientDetails";
import Prediction from "./pages/Prediction";
import RiskAnalysis from "./pages/RiskAnalysis";
import Alerts from "./pages/Alerts";

import Loading from "./components/Loading";
import ErrorMessage from "./components/ErrorMessage";

const navigation = [
  {
    name: "Dashboard",
    path: "/",
    icon: LayoutDashboard,
  },
  {
    name: "Patient Details",
    path: "/patients",
    icon: Users,
  },
  {
    name: "Prediction",
    path: "/prediction",
    icon: BrainCircuit,
  },
  {
    name: "Risk Analysis",
    path: "/risk-analysis",
    icon: ChartNoAxesCombined,
  },
  {
    name: "Alerts",
    path: "/alerts",
    icon: Bell,
  },
];

function Login() {
  const [token, setToken] = useState("");

  const {
    login,
    authLoading,
    authError,
  } = useApp();

  const handleSubmit = async (event) => {
    event.preventDefault();

    if (!token.trim()) {
      return;
    }

    await login(token);
  };

  return (
    <div className="login-page">
      <div className="login-card">
        <Activity size={48} color="#0f766e" />

        <h1>SepsisAI</h1>

        <p>
          Multimodal Deep Learning for Early Sepsis Prediction
        </p>

        <div className="notice space-top">
          Research environment. Use authorized,
          de-identified data only.
        </div>

        <ErrorMessage message={authError} />

        <form onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="token">API Access Token</label>

            <input
              id="token"
              type="password"
              placeholder="Enter your backend API token"
              value={token}
              onChange={(event) => setToken(event.target.value)}
              autoComplete="off"
              required
            />
          </div>

          <button
            className="btn full-width"
            type="submit"
            disabled={authLoading || !token.trim()}
          >
            <ShieldCheck size={18} />

            {authLoading ? "Verifying..." : "Access Dashboard"}
          </button>
        </form>

        <p className="space-top muted">
          Your token is held in memory for this session.
        </p>
      </div>
    </div>
  );
}

function App() {
  const {
    authenticated,
    backendOnline,
    config,
    loading,
    error,
    lastUpdated,
    refreshData,
    clearError,
    logout,
  } = useApp();

  if (!authenticated) {
    return <Login />;
  }

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand">
          <Activity size={36} className="brand-icon" />

          <div>
            <h2>SepsisAI</h2>

            <p>Research Dashboard</p>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.path === "/"}
                className={({ isActive }) =>
                  `nav-link ${isActive ? "active" : ""}`
                }
              >
                <Icon size={19} />

                {item.name}
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <p>Multimodal AI Research System</p>

          <button
            type="button"
            className="btn full-width"
            onClick={logout}
          >
            <LogOut size={17} />

            Sign Out
          </button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <h3>Early Sepsis Prediction</h3>

            <p>
              {lastUpdated
                ? `Last updated ${lastUpdated.toLocaleTimeString()}`
                : "Waiting for data"}
            </p>
          </div>

          <div className="actions">
            <span
              className={`badge ${
                backendOnline === true
                  ? "badge-success"
                  : backendOnline === false
                    ? "badge-danger"
                    : "badge-warning"
              }`}
            >
              {backendOnline === true
                ? "API connected"
                : backendOnline === false
                  ? "API unavailable"
                  : "Checking API"}
            </span>

            <span
              className={`badge ${
                config?.model_configured
                  ? "badge-success"
                  : "badge-warning"
              }`}
            >
              {config?.model_configured
                ? "Model connected"
                : config
                  ? "Model unavailable"
                  : "Model status unknown"}
            </span>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={refreshData}
              disabled={loading}
            >
              <RefreshCw size={16} />

              {loading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </header>

        <div className="page">
          <div className="notice">
            Research prototype only. Outputs are not validated
            for clinical decision-making.
          </div>

          <ErrorMessage
            message={error}
            onRetry={refreshData}
            onDismiss={clearError}
          />

          {loading && !lastUpdated ? (
            <Loading message="Connecting to research database..." />
          ) : !lastUpdated ? (
            <div className="card">
              <p>Data could not be loaded.</p>

              <button
                className="btn space-top"
                onClick={refreshData}
              >
                Try again
              </button>
            </div>
          ) : (
            <Routes>
              <Route path="/" element={<Dashboard />} />

              <Route
                path="/patients"
                element={<PatientDetails />}
              />

              <Route
                path="/prediction"
                element={<Prediction />}
              />

              <Route
                path="/risk-analysis"
                element={<RiskAnalysis />}
              />

              <Route
                path="/alerts"
                element={<Alerts />}
              />

              <Route
                path="*"
                element={<Navigate to="/" replace />}
              />
            </Routes>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;