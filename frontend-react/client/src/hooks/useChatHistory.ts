import { useState, useCallback, useEffect } from "react";
import { getJson, postJson } from "@/lib/api";

export interface SessionSummary {
  session_id: string;
  title: string;
  model?: string;
  persistent_storage: boolean;
  created_at: string;
  updated_at: string;
}

export function useChatHistory() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchSessions = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getJson<SessionSummary[]>("/chat/sessions");
      if (data) {
        setSessions(data);
      }
    } catch (err) {
      setError("Failed to fetch chat history");
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, []);

  const deleteSession = useCallback(async (sessionId: string) => {
    try {
      // Note: We'd normally use deleteJson, but postJson or a fetch wrapper works
      const response = await fetch(`${import.meta.env.VITE_BACKEND_URL || "http://localhost:8000"}/chat/sessions/${sessionId}`, {
        method: "DELETE",
        headers: {
          Authorization: `Bearer ${localStorage.getItem("auth_token")}`,
        },
      });
      if (response.ok) {
        setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
        return true;
      }
    } catch (err) {
      console.error("Failed to delete session:", err);
    }
    return false;
  }, []);

  useEffect(() => {
    fetchSessions();
  }, [fetchSessions]);

  return {
    sessions,
    loading,
    error,
    refreshSessions: fetchSessions,
    deleteSession,
  };
}
