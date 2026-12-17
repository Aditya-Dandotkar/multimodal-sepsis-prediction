import { AlertCircle, RefreshCw, X } from "lucide-react";

export default function ErrorMessage({
  message,
  onRetry,
  onDismiss,
}) {
  if (!message) {
    return null;
  }

  return (
    <div className="error-box" role="alert">
      <div
        className="actions"
        style={{ justifyContent: "space-between" }}
      >
        <div className="actions">
          <AlertCircle size={19} />

          <span>{message}</span>
        </div>

        <div className="actions">
          {onRetry && (
            <button
              type="button"
              className="btn btn-secondary btn-small"
              onClick={onRetry}
            >
              <RefreshCw size={15} />

              Retry
            </button>
          )}

          {onDismiss && (
            <button
              type="button"
              className="btn btn-secondary btn-small"
              onClick={onDismiss}
              aria-label="Dismiss error"
            >
              <X size={16} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}