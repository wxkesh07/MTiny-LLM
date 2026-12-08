import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Composer from "./components/Composer";
import EmptyState from "./components/EmptyState";
import MessageBubble, { type Message } from "./components/MessageBubble";
import SettingsSheet from "./components/SettingsSheet";
import TopBar from "./components/TopBar";
import {
  createBridge,
  type BackendType,
  type ChatMessage,
  type ModelInfo,
  type SamplingParams,
} from "./lib/bridge";

const DEFAULT_PARAMS: SamplingParams = {
  temperature: 0.7,
  topP: 0.95,
  topK: 40,
  maxTokens: 512,
};

export default function App() {
  const bridge = useMemo(() => createBridge(), []);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [loadingModel, setLoadingModel] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [params, setParams] = useState<SamplingParams>(DEFAULT_PARAMS);
  const [backend, setBackend] = useState<BackendType>("cpu");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const idRef = useRef(0);
  const threadRef = useRef<HTMLDivElement>(null);
  const activeRequest = useRef<string | null>(null);
  const messagesRef = useRef<Message[]>([]);

  const nextId = () => {
    idRef.current += 1;
    return `m${idRef.current}`;
  };

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    const el = threadRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const handleLoad = useCallback(async () => {
    if (loadingModel) return;
    setLoadingModel(true);
    try {
      const available = await bridge.listModels();
      if (available.length === 0) {
        throw new Error("No GGUF model found in the app bundle.");
      }
      const loaded = await bridge.loadModel(available[0].path, backend);
      setModel(loaded);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: nextId(),
          role: "assistant",
          content: error instanceof Error ? error.message : "Could not load the model.",
          error: true,
        },
      ]);
    } finally {
      setLoadingModel(false);
    }
  }, [backend, bridge, loadingModel]);

  const send = useCallback(
    (text: string) => {
      if (!model || busy) return;

      const userMessage: Message = { id: nextId(), role: "user", content: text };
      const assistantId = nextId();
      const history: ChatMessage[] = [...messagesRef.current, userMessage].map((message) => ({
        role: message.role,
        content: message.content,
      }));

      const payload: ChatMessage[] = systemPrompt.trim()
        ? [{ role: "system", content: systemPrompt.trim() }, ...history]
        : history;

      setMessages((prev) => [
        ...prev,
        userMessage,
        { id: assistantId, role: "assistant", content: "", streaming: true },
      ]);
      setBusy(true);

      const requestId = nextId();
      activeRequest.current = requestId;

      bridge.generate(requestId, payload, params, {
        onToken(token) {
          setMessages((prev) =>
            prev.map((message) =>
              message.id === assistantId
                ? { ...message, content: message.content + token }
                : message,
            ),
          );
        },
        onDone(stats) {
          activeRequest.current = null;
          setBusy(false);
          setMessages((prev) =>
            prev.map((message) =>
              message.id === assistantId ? { ...message, streaming: false, stats } : message,
            ),
          );
        },
        onError(message) {
          activeRequest.current = null;
          setBusy(false);
          setMessages((prev) =>
            prev.map((entry) =>
              entry.id === assistantId
                ? { ...entry, streaming: false, error: true, content: entry.content || message }
                : entry,
            ),
          );
        },
      });
    },
    [bridge, busy, model, params, systemPrompt],
  );

  const stop = useCallback(() => {
    const requestId = activeRequest.current;
    if (!requestId) return;
    bridge.stop(requestId);
    activeRequest.current = null;
    setBusy(false);
    setMessages((prev) =>
      prev.map((message) =>
        message.streaming
          ? {
              ...message,
              streaming: false,
              content: message.content || "Stopped before the first token.",
            }
          : message,
      ),
    );
  }, [bridge]);

  const reset = useCallback(() => {
    if (busy) stop();
    setMessages([]);
  }, [busy, stop]);

  return (
    <div className="app">
      <TopBar
        model={model}
        loading={loadingModel}
        demo={bridge.kind === "mock"}
        canReset={messages.length > 0}
        onReset={reset}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <main className="thread" ref={threadRef}>
        {messages.length === 0 ? (
          <EmptyState
            model={model}
            loading={loadingModel}
            onLoad={handleLoad}
            onPick={send}
          />
        ) : (
          <div className="thread__list">
            {messages.map((message) => (
              <MessageBubble key={message.id} message={message} />
            ))}
          </div>
        )}
      </main>

      <Composer
        busy={busy}
        disabled={!model}
        disabledReason={loadingModel ? "Loading model…" : "Load a model to start"}
        onSend={send}
        onStop={stop}
      />

      <SettingsSheet
        open={settingsOpen}
        params={params}
        backend={backend}
        systemPrompt={systemPrompt}
        deviceLabel={bridge.deviceLabel}
        onClose={() => setSettingsOpen(false)}
        onParams={setParams}
        onBackend={setBackend}
        onSystemPrompt={setSystemPrompt}
      />
    </div>
  );
}
