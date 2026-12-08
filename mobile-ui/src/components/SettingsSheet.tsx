import type { BackendType, SamplingParams } from "../lib/bridge";

interface SettingsSheetProps {
  open: boolean;
  params: SamplingParams;
  backend: BackendType;
  systemPrompt: string;
  deviceLabel: string;
  onClose: () => void;
  onParams: (next: SamplingParams) => void;
  onBackend: (next: BackendType) => void;
  onSystemPrompt: (next: string) => void;
}

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format?: (value: number) => string;
  onChange: (value: number) => void;
}

function SliderRow({ label, value, min, max, step, format, onChange }: SliderRowProps) {
  return (
    <label className="control">
      <span className="control__label">
        {label}
        <span className="control__value">{format ? format(value) : value}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

export default function SettingsSheet({
  open,
  params,
  backend,
  systemPrompt,
  deviceLabel,
  onClose,
  onParams,
  onBackend,
  onSystemPrompt,
}: SettingsSheetProps) {
  return (
    <div className={`sheet ${open ? "sheet--open" : ""}`} aria-hidden={!open}>
      <button className="sheet__scrim" onClick={onClose} aria-label="Close settings" />
      <div className="sheet__panel" role="dialog" aria-label="Generation settings">
        <div className="sheet__handle" aria-hidden="true" />
        <div className="sheet__header">
          <h2>Generation</h2>
          <button className="text-btn" onClick={onClose}>
            Done
          </button>
        </div>

        <div className="sheet__body">
          <SliderRow
            label="Temperature"
            value={params.temperature}
            min={0}
            max={1.5}
            step={0.05}
            format={(value) => value.toFixed(2)}
            onChange={(temperature) => onParams({ ...params, temperature })}
          />
          <SliderRow
            label="Top-p"
            value={params.topP}
            min={0.1}
            max={1}
            step={0.01}
            format={(value) => value.toFixed(2)}
            onChange={(topP) => onParams({ ...params, topP })}
          />
          <SliderRow
            label="Top-k"
            value={params.topK}
            min={1}
            max={100}
            step={1}
            onChange={(topK) => onParams({ ...params, topK })}
          />
          <SliderRow
            label="Max tokens"
            value={params.maxTokens}
            min={16}
            max={1024}
            step={16}
            onChange={(maxTokens) => onParams({ ...params, maxTokens })}
          />

          <div className="control">
            <span className="control__label">Backend</span>
            <div className="segmented">
              {(["cpu", "vulkan", "metal"] as BackendType[]).map((option) => (
                <button
                  key={option}
                  className={backend === option ? "segmented__item is-active" : "segmented__item"}
                  onClick={() => onBackend(option)}
                >
                  {option.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <label className="control">
            <span className="control__label">System prompt</span>
            <textarea
              className="control__textarea"
              rows={3}
              value={systemPrompt}
              placeholder="You are a concise assistant."
              onChange={(event) => onSystemPrompt(event.target.value)}
            />
          </label>

          <p className="sheet__foot">Host: {deviceLabel}</p>
        </div>
      </div>
    </div>
  );
}
