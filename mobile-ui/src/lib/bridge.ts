/**
 * Bridge between the MTiny chat UI and the native inference engine.
 *
 * Two implementations exist:
 *  - "native": talks to the Android / iOS host that wraps core/ (mtiny::InferenceEngine).
 *  - "mock":   a local simulator used for design work and browser preview.
 *
 * ---------------------------------------------------------------------------
 * NATIVE CONTRACT (implemented once per platform, injected before this bundle loads)
 * ---------------------------------------------------------------------------
 * The host injects a global object:
 *
 *   window.MTinyNative = {
 *     deviceLabel: "Pixel 8 · CPU",              // optional, shown in the UI
 *     listModels(): string,                      // JSON ModelInfo[]
 *     loadModel(path: string, backend: string): string, // JSON ModelInfo, synchronous or blocking on a worker
 *     generate(requestId: string, requestJson: string): void, // streams events back
 *     stop(requestId: string): void,
 *   }
 *
 * and pushes events by evaluating:
 *
 *   window.__mtinyOnEvent(JSON.stringify(event))
 *
 * where event is one of:
 *   { type: "token", requestId, token }
 *   { type: "done",  requestId, tokens, elapsedMs }
 *   { type: "error", requestId, message }
 *
 * `generate` receives:
 *   { requestId, messages: ChatMessage[], params: SamplingParams }
 *   Chat roles are "system" | "user" | "assistant"; the host formats the
 *   chat template and calls the C API (mtiny_tokenize / mtiny_generate).
 */

export type BackendType = "cpu" | "metal" | "vulkan";
export type Role = "system" | "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
}

export interface ModelInfo {
  path: string;
  name: string;
  sizeBytes: number;
}

export interface SamplingParams {
  temperature: number;
  topP: number;
  topK: number;
  maxTokens: number;
}

export interface GenStats {
  tokens: number;
  elapsedMs: number;
  tokensPerSecond: number;
}

export interface GenerateHandlers {
  onToken: (token: string) => void;
  onDone: (stats: GenStats) => void;
  onError: (message: string) => void;
}

export interface HostBridge {
  kind: "native" | "mock";
  deviceLabel: string;
  listModels: () => Promise<ModelInfo[]>;
  loadModel: (path: string, backend: BackendType) => Promise<ModelInfo>;
  generate: (
    requestId: string,
    messages: ChatMessage[],
    params: SamplingParams,
    handlers: GenerateHandlers,
  ) => void;
  stop: (requestId: string) => void;
}

type NativeEvent =
  | { type: "token"; requestId: string; token: string }
  | { type: "done"; requestId: string; tokens: number; elapsedMs: number }
  | { type: "error"; requestId: string; message: string };

interface NativeHost {
  deviceLabel?: string;
  listModels: () => string;
  loadModel: (path: string, backend: string) => string;
  generate: (requestId: string, requestJson: string) => void;
  stop: (requestId: string) => void;
}

declare global {
  interface Window {
    MTinyNative?: NativeHost;
    __mtinyOnEvent?: (eventJson: string) => void;
  }
}

export function formatBytes(bytes: number): string {
  if (!bytes) return "unknown size";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${Math.round(bytes / 1024 ** 2)} MB`;
}

function createNativeBridge(host: NativeHost): HostBridge {
  // requestId -> handlers for the stream that is currently running.
  const pending = new Map<string, GenerateHandlers>();

  window.__mtinyOnEvent = (eventJson: string) => {
    let event: NativeEvent;
    try {
      event = JSON.parse(eventJson) as NativeEvent;
    } catch {
      return;
    }
    const handlers = pending.get(event.requestId);
    if (!handlers) return;

    if (event.type === "token") {
      handlers.onToken(event.token);
      return;
    }

    pending.delete(event.requestId);
    if (event.type === "done") {
      const seconds = Math.max(event.elapsedMs / 1000, 0.001);
      handlers.onDone({
        tokens: event.tokens,
        elapsedMs: event.elapsedMs,
        tokensPerSecond: event.tokens / seconds,
      });
    } else {
      handlers.onError(event.message || "Inference failed on device.");
    }
  };

  return {
    kind: "native",
    deviceLabel: host.deviceLabel ?? "On-device",
    listModels: async () => JSON.parse(host.listModels()) as ModelInfo[],
    loadModel: async (path, backend) =>
      JSON.parse(host.loadModel(path, backend)) as ModelInfo,
    generate: (requestId, messages, params, handlers) => {
      pending.set(requestId, handlers);
      host.generate(requestId, JSON.stringify({ requestId, messages, params }));
    },
    stop: (requestId) => {
      host.stop(requestId);
      // The host ends the stream; do not leave the request hanging forever.
      window.setTimeout(() => pending.delete(requestId), 5000);
    },
  };
}

export function createBridge(): HostBridge {
  if (typeof window !== "undefined" && window.MTinyNative) {
    return createNativeBridge(window.MTinyNative);
  }
  return createDemoBridge();
}

// ---------------------------------------------------------------------------
// Demo host: simulates a loaded TinyLlama so the UI can be developed in a
// browser. Text is canned; no model runs here.
// ---------------------------------------------------------------------------

const DEMO_MODEL: ModelInfo = {
  path: "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
  name: "TinyLlama 1.1B Chat · Q4_K_M",
  sizeBytes: 668788096,
};

function demoReply(prompt: string): string {
  const topic = prompt.replace(/\s+/g, " ").trim().slice(0, 80);
  return [
    `Here is a short answer about "${topic}".`,
    "",
    "This screen is the demo host, so the text you are reading is canned. The same UI, loaded in the MTiny app on a phone, streams real tokens from the C++ engine through the bridge described in src/lib/bridge.ts.",
    "",
    "Things worth trying while you look around: open the sliders to change sampling, stop a reply mid-stream, or start a new chat from the header menu.",
  ].join("\n");
}

function createDemoBridge(): HostBridge {
  const timers = new Set<number>();

  return {
    kind: "mock",
    deviceLabel: "Preview host",
    listModels: async () => [DEMO_MODEL],
    loadModel: async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 900));
      return DEMO_MODEL;
    },
    generate: (_requestId, messages, params, handlers) => {
      const lastUser = [...messages].reverse().find((m) => m.role === "user");
      const text = demoReply(lastUser?.content ?? "hello");
      const chunks = text.match(/\S+\s*/g) ?? [text];
      let index = 0;
      let emitted = 0;
      const startedAt = performance.now();
      let cancelled = false;

      const schedule = (fn: () => void, delay: number) => {
        const timer = window.setTimeout(() => {
          timers.delete(timer);
          fn();
        }, delay);
        timers.add(timer);
      };

      // Keep the reply inside the user's max-token budget.
      const view = [] as string[];
      for (const chunk of chunks) {
        if (view.join("").split(/\s+/).length > params.maxTokens) break;
        view.push(chunk);
      }

      const tick = () => {
        if (cancelled) return;
        if (index >= view.length) {
          const elapsedMs = performance.now() - startedAt;
          handlers.onDone({
            tokens: emitted,
            elapsedMs,
            tokensPerSecond: emitted / Math.max(elapsedMs / 1000, 0.001),
          });
          return;
        }
        const chunk = view[index++] ?? "";
        emitted += 1;
        if (params.temperature > 1.2 && Math.random() < 0.15) {
          handlers.onError("Sampler diverged — temperature is above the demo limit.");
          return;
        }
        handlers.onToken(chunk);
        schedule(tick, 22 + Math.random() * 30);
      };

      schedule(tick, 420);
    },
    stop: () => {
      for (const timer of timers) window.clearTimeout(timer);
      timers.clear();
    },
  };
}
