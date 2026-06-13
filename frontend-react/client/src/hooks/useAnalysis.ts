import { useState, useCallback, useRef } from "react";
import { getJson, postJson } from "@/lib/api";

export interface AnalysisModule {
  name: string;
  display_name?: string;
  description: string;
  input_schema: {
    type: string;
    properties: Record<string, any>;
    required?: string[];
  };
}

export interface AnalysisJob {
  job_id: string;
  status: "PENDING" | "STARTED" | "PROGRESS" | "SUCCESS" | "FAILURE";
  progress?: number;
  result?: any;
  error?: string;
}

export interface AnalysisHistoryItem {
  job_id: string;
  module_name: string;
  created_at: string;
  status: string;
}

/**
 * Hook for managing analysis modules and jobs
 */
export function useAnalysis() {
  const [modules, setModules] = useState<AnalysisModule[]>([]);
  const [job, setJob] = useState<AnalysisJob | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollingRef = useRef<NodeJS.Timeout | null>(null);

  // Fetch available analysis modules
  const fetchModules = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      // Backend returns a bare array of modules
      const response = await getJson<AnalysisModule[] | { modules: AnalysisModule[] }>(
        "/analysis/modules"
      );

      let moduleItems: AnalysisModule[] = [];
      if (Array.isArray(response)) {
        moduleItems = response;
      } else if (response && typeof response === 'object' && 'modules' in response) {
        moduleItems = response.modules;
      }

      setModules(moduleItems);
      return moduleItems;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to fetch modules";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }

    return [];
  }, []);

  // Submit an analysis job
  const submitJob = useCallback(
    async (moduleName: string, config: Record<string, any>) => {
      setLoading(true);
      setError(null);
      try {
        const response = await postJson<{ job_id: string }>(
          "/analysis/run",
          {
            module_name: moduleName,
            config,
          }
        );

        if (response?.job_id) {
          setJob({
            job_id: response.job_id,
            status: "PENDING",
          });
          return response.job_id;
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to submit job";
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }

      return null;
    },
    []
  );

  // Poll job status
  const pollJobStatus = useCallback(
    async (jobId: string, onStatusChange?: (status: AnalysisJob) => void) => {
      // Clear any existing polling
      if (pollingRef.current) {
        clearInterval(pollingRef.current);
      }

      const poll = async () => {
        try {
          const response = await getJson<AnalysisJob>(
            `/analysis/status/${jobId}`
          );

          if (response) {
            setJob(response);
            if (onStatusChange) {
              onStatusChange(response);
            }

            // Stop polling if job is done
            if (
              response.status === "SUCCESS" ||
              response.status === "FAILURE"
            ) {
              if (pollingRef.current) {
                clearInterval(pollingRef.current);
                pollingRef.current = null;
              }
            }
          }
        } catch (err) {
          console.error("Polling error:", err);
        }
      };

      // Initial poll
      await poll();

      // Set up interval polling (every 5 seconds)
      pollingRef.current = setInterval(poll, 5000);
    },
    []
  );

  // Stop polling
  const stopPolling = useCallback(() => {
    if (pollingRef.current) {
      clearInterval(pollingRef.current);
      pollingRef.current = null;
    }
  }, []);

  // Fetch analysis history
  const fetchHistory = useCallback(async (limit: number = 15) => {
    setLoading(true);
    setError(null);
    try {
      // Backend returns a bare array for history
      const response = await getJson<AnalysisHistoryItem[] | { history: AnalysisHistoryItem[] }>(
        "/analysis/history",
        { limit }
      );

      let historyItems: AnalysisHistoryItem[] = [];
      if (Array.isArray(response)) {
        historyItems = response;
      } else if (response && typeof response === 'object' && 'history' in response) {
        historyItems = response.history;
      }

      setHistory(historyItems);
      return historyItems;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to fetch history";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }

    return [];
  }, []);

  return {
    modules,
    job,
    history,
    loading,
    error,
    fetchModules,
    submitJob,
    pollJobStatus,
    stopPolling,
    fetchHistory,
  };
}
