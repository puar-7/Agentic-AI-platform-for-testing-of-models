import React from "react";
import { Card } from "@/components/ui/card";
import { ChatMessage as ChatMessageType } from "@/hooks/useChat";

interface ChatMessageProps {
  message: ChatMessageType;
}

export default function ChatMessage({ message }: ChatMessageProps) {
  const isUser = message.role === "user";

  // Group sources by filename
  const groupedSources = React.useMemo(() => {
    if (!message.sources) return {};

    const groups: Record<string, Set<number>> = {};
    message.sources.forEach((src) => {
      const metadata = src.metadata || {};
      if (metadata.source_type !== "document") return;

      const source = metadata.source || "Unknown";
      const filename = source.split("/").pop() || source;
      const page = metadata.page;

      if (!groups[filename]) {
        groups[filename] = new Set();
      }
      if (page !== undefined) {
        groups[filename].add(page + 1);
      }
    });

    return groups;
  }, [message.sources]);

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <Card
        className={`max-w-xs lg:max-w-md px-4 py-3 ${
          isUser
            ? "bg-primary text-primary-foreground"
            : "bg-card text-card-foreground"
        }`}
      >
        <p className="text-sm whitespace-pre-wrap">{message.content}</p>

        {/* Citations */}
        {Object.keys(groupedSources).length > 0 && (
          <div className="mt-3 pt-3 border-t border-current border-opacity-20 space-y-1">
            <p className="text-xs font-semibold opacity-75">Sources:</p>
            {Object.entries(groupedSources).map(([filename, pages]) => {
              const pageArray = Array.from(pages).sort((a, b) => a - b);
              const pageStr =
                pageArray.length === 1
                  ? `Page ${pageArray[0]}`
                  : `Pages ${pageArray.join(", ")}`;

              return (
                <p key={filename} className="text-xs opacity-75">
                  📄 {filename} • {pageStr}
                </p>
              );
            })}
          </div>
        )}
      </Card>
    </div>
  );
}
