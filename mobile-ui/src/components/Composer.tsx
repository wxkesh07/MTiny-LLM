import { useEffect, useRef, useState } from "react";

interface ComposerProps {
  busy: boolean;
  disabled: boolean;
  disabledReason?: string;
  onSend: (text: string) => void;
  onStop: () => void;
}

export default function Composer({
  busy,
  disabled,
  disabledReason,
  onSend,
  onStop,
}: ComposerProps) {
  const [value, setValue] = useState("");
  const areaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = areaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [value]);

  const submit = () => {
    const text = value.trim();
    if (!text || busy || disabled) return;
    onSend(text);
    setValue("");
  };

  return (
    <footer className="composer">
      <div className={`composer__field ${disabled ? "composer__field--off" : ""}`}>
        <textarea
          ref={areaRef}
          rows={1}
          value={value}
          placeholder={disabled ? (disabledReason ?? "Load a model first") : "Message TinyLlama…"}
          disabled={disabled}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
        />
        {busy ? (
          <button className="send send--stop" onClick={onStop} aria-label="Stop generating">
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <rect x="7" y="7" width="10" height="10" rx="2.2" fill="currentColor" />
            </svg>
          </button>
        ) : (
          <button
            className="send"
            onClick={submit}
            disabled={disabled || value.trim().length === 0}
            aria-label="Send message"
          >
            <svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true">
              <path
                d="M4.5 11.2 19 4.6c.7-.3 1.4.4 1.1 1.1l-6.6 14.5c-.3.7-1.3.7-1.6 0l-2.3-5.2-5.2-2.3c-.7-.3-.7-1.3.1-1.5Z"
                fill="currentColor"
              />
            </svg>
          </button>
        )}
      </div>
      <p className="composer__hint">
        Runs fully on device · 1.1B params · responses can be wrong
      </p>
    </footer>
  );
}
