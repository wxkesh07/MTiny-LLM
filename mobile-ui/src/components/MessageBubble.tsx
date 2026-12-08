import type { GenStats } from "../lib/bridge";

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  error?: boolean;
  stats?: GenStats;
}

export default function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";

  return (
    <div className={`msg ${isUser ? "msg--user" : "msg--assistant"}`}>
      {!isUser && (
        <div className="msg__avatar" aria-hidden="true">
          mt
        </div>
      )}
      <div className={`bubble ${message.error ? "bubble--error" : ""}`}>
        <div className="bubble__text">
          {message.content}
          {message.streaming && <span className="caret" aria-hidden="true" />}
        </div>
        {message.stats && (
          <div className="bubble__stats">
            {message.stats.tokens} tok · {message.stats.tokensPerSecond.toFixed(1)} tok/s
          </div>
        )}
      </div>
    </div>
  );
}
