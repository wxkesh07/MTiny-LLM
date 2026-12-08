import type { ModelInfo } from "../lib/bridge";

interface TopBarProps {
  model: ModelInfo | null;
  loading: boolean;
  demo: boolean;
  canReset: boolean;
  onReset: () => void;
  onOpenSettings: () => void;
}

export default function TopBar({
  model,
  loading,
  demo,
  canReset,
  onReset,
  onOpenSettings,
}: TopBarProps) {
  return (
    <header className="topbar">
      <div className="topbar__identity">
        <div className="topbar__mark" aria-hidden="true">
          mt
        </div>
        <div className="topbar__text">
          <div className="topbar__title">
            MTiny
            {demo && <span className="pill">demo</span>}
          </div>
          <div className="topbar__model">
            {loading ? (
              <span className="dot dot--busy" />
            ) : (
              <span className={model ? "dot dot--on" : "dot"} />
            )}
            {loading ? "Loading model…" : (model?.name ?? "No model loaded")}
          </div>
        </div>
      </div>

      <div className="topbar__actions">
        {canReset && (
          <button className="icon-btn" onClick={onReset} aria-label="New chat">
            <svg viewBox="0 0 24 24" width="19" height="19" aria-hidden="true">
              <path
                d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8A2.5 2.5 0 0 1 17.5 16H9l-4.2 3.6A.8.8 0 0 1 3.5 19v-3a2 2 0 0 1-.5-1.3v-9Z"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinejoin="round"
              />
            </svg>
          </button>
        )}
        <button className="icon-btn" onClick={onOpenSettings} aria-label="Settings">
          <svg viewBox="0 0 24 24" width="19" height="19" aria-hidden="true">
            <path
              d="M4 7h9m3 0h4M4 12h3m3 0h10M4 17h7m3 0h6"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
            />
            <circle cx="15" cy="7" r="1.8" fill="currentColor" />
            <circle cx="9" cy="12" r="1.8" fill="currentColor" />
            <circle cx="13" cy="17" r="1.8" fill="currentColor" />
          </svg>
        </button>
      </div>
    </header>
  );
}
