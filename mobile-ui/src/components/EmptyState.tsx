import { formatBytes, type ModelInfo } from "../lib/bridge";

interface EmptyStateProps {
  model: ModelInfo | null;
  loading: boolean;
  onLoad: () => void;
  onPick: (prompt: string) => void;
}

const SUGGESTIONS = [
  "Explain what a KV cache does in one paragraph.",
  "Write a haiku about running a model on a phone.",
  "Summarise the difference between Q4_K_M and Q8_0.",
];

export default function EmptyState({ model, loading, onLoad, onPick }: EmptyStateProps) {
  if (!model) {
    return (
      <div className="empty">
        <div className="empty__orb" aria-hidden="true" />
        <h1>Run a model on this device</h1>
        <p>
          {loading
            ? "Reading weights into memory…"
            : "Nothing is loaded yet. Pick the GGUF file that shipped with the app to begin."}
        </p>
        <button className="primary-btn" onClick={onLoad} disabled={loading}>
          {loading ? "Loading…" : "Load TinyLlama 1.1B"}
        </button>
        <p className="empty__meta">Q4_K_M · {formatBytes(668788096)} · CPU backend</p>
      </div>
    );
  }

  return (
    <div className="empty">
      <div className="empty__orb" aria-hidden="true" />
      <h1>Ask anything</h1>
      <p>Everything runs locally. Nothing leaves the phone.</p>
      <div className="suggestions">
        {SUGGESTIONS.map((prompt) => (
          <button key={prompt} className="suggestion" onClick={() => onPick(prompt)}>
            {prompt}
          </button>
        ))}
      </div>
    </div>
  );
}
