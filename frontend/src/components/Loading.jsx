export default function Loading({
  message = "Loading data...",
}) {
  return (
    <div
      className="loading"
      role="status"
      aria-live="polite"
    >
      <div className="spinner" />

      <p>{message}</p>
    </div>
  );
}