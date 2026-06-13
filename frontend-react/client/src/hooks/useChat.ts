import { useState, useCallback } from "react";
import { getJson, postJson } from "@/lib/api";

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  sources?: Array<{
    metadata: {
      source_type: string;
      source: string;
      page?: number;
    };
  }>;
}

export interface ChatSession {
  session_id: string;
  messages: ChatMessage[];
  model: string;
  persistent_storage: boolean;
}

/**
 * Hook for managing chat sessions and messages
 */
export function useChat() {
  const [session, setSession] = useState<ChatSession | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Fetch an existing session
  const fetchSession = useCallback(async (sessionId: string) => {
    setLoading(true);
    setError(null);
    try {
      const data = await getJson<any>(`/chat/sessions/${sessionId}`);
      if (data) {
        setSession({
          session_id: data.session_id,
          messages: data.messages || [],
          model: data.model || "",
          persistent_storage: data.persistent_storage ?? true,
        });
      }
    } catch (err) {
      setError("Failed to load chat session");
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, []);

  // Create a new chat session
  const createSession = useCallback(async (model: string, persistent: boolean = true) => {
    setLoading(true);
    setError(null);
    try {
      const newSession: ChatSession = {
        session_id: `session-${Date.now()}`,
        messages: [],
        model,
        persistent_storage: persistent,
      };
      setSession(newSession);
      return newSession;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to create session";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }
  }, []);

  // Send a message to the chat
  const sendMessage = useCallback(
    async (content: string, model: string) => {
      if (!session) {
        setError("No active session");
        return null;
      }

      setLoading(true);
      setError(null);
      try {
        // Add user message to local state
        const userMessage: ChatMessage = {
          role: "user",
          content,
        };

        setSession((prev) =>
          prev
            ? {
                ...prev,
                messages: [...prev.messages, userMessage],
              }
            : null
        );

        // Call backend
        const response = await postJson<{
          answer: string;
          sources: any[];
          session_id: string;
        }>("/chat/", {
          query: content,
          history: session.messages.map(({ role, content }) => ({ role, content })),
          model,
          persistent_storage: session.persistent_storage,
          session_id: session.session_id.startsWith("session-")
            ? undefined
            : session.session_id,
        });

        if (response) {
          const assistantMessage: ChatMessage = {
            role: "assistant",
            content: response.answer,
            sources: response.sources,
          };

          setSession((prev) =>
            prev
              ? {
                  ...prev,
                  messages: [...prev.messages, assistantMessage],
                  session_id: response.session_id,
                }
              : null
          );

          return response;
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to send message";
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [session]
  );

  // Clear chat history
  const clearHistory = useCallback(() => {
    setSession(null);
  }, []);

  return {
    session,
    loading,
    error,
    fetchSession,
    createSession,
    sendMessage,
    clearHistory,
  };
}
