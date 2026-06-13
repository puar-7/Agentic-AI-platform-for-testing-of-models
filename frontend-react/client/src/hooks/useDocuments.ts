import { useState, useCallback } from "react";
import { getJson, postFiles } from "@/lib/api";

export interface Document {
  filename: string;
  size: number;
  uploaded_at: string;
  persistent: boolean;
}

export interface UploadResult {
  indexed: number;
  queued: number;
  skipped: number;
  unsupported: number;
  failed: number;
  eventIds: string[];
  details: {
    indexed: string[];
    queued: string[];
    skipped: string[];
    unsupported: string[];
    failed: string[];
  };
}

export interface IngestionEvent {
  event_id: string;
  filename: string;
  status: "queued" | "indexing" | "indexed" | "failed" | string;
  error?: string | null;
  chunk_count?: number | null;
}

function toList(value: unknown): any[] {
  return Array.isArray(value) ? value : [];
}

function normalizeUploadResult(response: any): UploadResult {
  const indexed = toList(response?.indexed);
  const queued = toList(response?.queued);
  const skipped = toList(response?.skipped_duplicates ?? response?.skipped);
  const unsupported = toList(response?.skipped_unsupported ?? response?.unsupported);
  const failed = toList(response?.failed);
  const eventIds = toList(response?.event_ids).map(String);

  return {
    indexed: typeof response?.indexed === "number" ? response.indexed : indexed.length,
    queued: queued.length,
    skipped: typeof response?.skipped === "number" ? response.skipped : skipped.length,
    unsupported:
      typeof response?.unsupported === "number" ? response.unsupported : unsupported.length,
    failed: typeof response?.failed === "number" ? response.failed : failed.length,
    eventIds,
    details: {
      indexed: indexed.map(String),
      queued: queued.map(String),
      skipped: skipped.map(String),
      unsupported: unsupported.map(String),
      failed: failed.map((item) =>
        typeof item === "string" ? item : `${item?.file || "Unknown"}: ${item?.reason || ""}`
      ),
    },
  };
}

/**
 * Hook for managing document uploads and listing
 */
export function useDocuments() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Fetch list of known documents
  const fetchDocuments = useCallback(
    async (sessionId?: string, persistent: boolean = false) => {
      setLoading(true);
      setError(null);
      try {
        const params: Record<string, string | boolean> = {};

        // If persistent is true, we DON'T send session_id to get global documents
        // If persistent is false, we MUST send session_id to get session-scoped documents
        if (!persistent && sessionId) {
          params.session_id = sessionId;
        }

        // The backend GET /documents ignores 'persistent' query param but returns metadata objects
        const response = await getJson<Document[] | { documents: Document[] }>(
          "/documents",
          params
        );

        let rawDocs: any[] = [];
        if (Array.isArray(response)) {
          rawDocs = response;
        } else if (response && typeof response === "object" && "documents" in response) {
          rawDocs = (response as any).documents;
        }

        // Normalize documents: backend might return strings (filenames) or objects
        const normalizedDocs: Document[] = (rawDocs || []).map((doc) => {
          if (typeof doc === "string") {
            return {
              filename: doc,
              size: 0,
              uploaded_at: new Date().toISOString(),
              persistent: persistent,
            };
          }
          // If it's an object, ensure it has the required fields
          return {
            filename: doc.filename || "Unknown",
            size: doc.size || 0,
            uploaded_at: doc.uploaded_at || doc.indexed_at || new Date().toISOString(),
            persistent: doc.persistent ?? persistent,
          } as Document;
        });

        setDocuments(normalizedDocs);
        return normalizedDocs;
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to fetch documents";
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    []
  );

  // Upload documents
  const uploadDocuments = useCallback(
    async (
      files: File[],
      sessionId?: string,
      persistent: boolean = false
    ): Promise<UploadResult | null> => {
      setLoading(true);
      setError(null);
      try {
        const formData = new FormData();

        // Add files
        files.forEach((file) => {
          formData.append("files", file);
        });

        // Add form fields
        if (sessionId) {
          formData.append("session_id", sessionId);
        }
        formData.append("persistent_storage", String(persistent));

        const response = await postFiles<any>("/upload-docs", formData);

        if (response) {
          // Refresh document list
          await fetchDocuments(sessionId, persistent);
          return normalizeUploadResult(response);
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to upload documents";
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }

      return null;
    },
    [fetchDocuments]
  );

  // Check Kafka ingestion status for queued uploads.
  // Backend: GET /upload-status?event_ids=a,b,c → { events: [...] }
  const checkUploadStatus = useCallback(
    async (eventIds: string[]): Promise<IngestionEvent[]> => {
      if (!eventIds.length) return [];
      try {
        const response = await getJson<{ events: IngestionEvent[] }>("/upload-status", {
          event_ids: eventIds.join(","),
        });
        return toList(response?.events);
      } catch (err) {
        console.error("Upload status check failed:", err);
        return [];
      }
    },
    []
  );

  return {
    documents,
    loading,
    error,
    fetchDocuments,
    uploadDocuments,
    checkUploadStatus,
  };
}