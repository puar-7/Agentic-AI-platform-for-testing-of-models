import { useState, useCallback } from "react";
import { getJson, postJson, getApiBase, getToken } from "@/lib/api";

export interface WorkflowResult {
  run_id: string;
  status: string;
  report_available: boolean;
  report_id?: string;
  white_box?: any;
  black_box?: any;
  plugin?: any;
  report?: any;
  timestamp: string;
}

export interface WorkflowHistoryItem {
  run_id: string;
  timestamp: string;
  execution_timestamp?: string; // Backend uses execution_timestamp
  dataset_name: string;
  model_name: string;
  status: string;
  execution_mode?: string;
}

function normalizeWorkflowResult(data: any): WorkflowResult {
  return {
    ...data,
    run_id: data?.run_id || data?.workflow_id || "current-run",
    status: data?.status || (data?.error ? "failure" : "success"),
    report_available: !!data?.report_available,
    report_id: data?.report_id,
    white_box: data?.white_box ?? data?.white_box_result,
    black_box: data?.black_box ?? data?.black_box_result,
    plugin: data?.plugin ?? data?.plugin_result,
    report: data?.report,
    timestamp: data?.timestamp || data?.execution_timestamp || new Date().toISOString(),
  };
}

/**
 * Hook for managing workflow execution and history
 */
export function useWorkflow() {
  const [result, setResult] = useState<WorkflowResult | null>(null);
  const [history, setHistory] = useState<WorkflowHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Submit a workflow configuration
  const submitWorkflow = useCallback(async (configText: string) => {
    setLoading(true);
    setError(null);
    try {
      const response = await postJson<WorkflowResult>("/workflow/", {
        config_text: configText,
      });

      if (response) {
        const normalized = normalizeWorkflowResult(response);
        setResult(normalized);
        return normalized;
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to submit workflow";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }

    return null;
  }, []);

  // Fetch workflow history
  const fetchHistory = useCallback(async (limit: number = 15) => {
    setLoading(true);
    setError(null);
    try {
      // Backend returns a bare array for history
      const response = await getJson<WorkflowHistoryItem[] | { history: WorkflowHistoryItem[] }>(
        "/workflow/history",
        { limit }
      );

      let historyItems: WorkflowHistoryItem[] = [];
      if (Array.isArray(response)) {
        historyItems = response;
      } else if (response && typeof response === 'object' && 'history' in response) {
        historyItems = (response as any).history;
      }

      // Normalize history items to ensure timestamp is available
      const normalizedHistory = historyItems.map(item => ({
        ...item,
        timestamp: item.execution_timestamp || item.timestamp || new Date().toISOString()
      }));

      setHistory(normalizedHistory);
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

  // Fetch a specific workflow run detail
  const fetchRunDetail = useCallback(async (runId: string) => {
    setLoading(true);
    setError(null);
    try {
      const response = await getJson<{ run_id: string; snapshot: any }>(
        `/workflow/history/${runId}`
      );

      if (response && response.snapshot) {
        // The snapshot contains the full state. We need to map it back to WorkflowResult
        const snapshot = response.snapshot;
        const finalState = snapshot.final_state || {};
        
        const result: WorkflowResult = normalizeWorkflowResult({
          run_id: snapshot.run_id,
          status: snapshot.status?.state || "unknown",
          report_available: !!finalState.report_available,
          report_id: finalState.report_id,
          white_box: finalState.white_box ?? finalState.white_box_result,
          black_box: finalState.black_box ?? finalState.black_box_result,
          plugin: finalState.plugin ?? finalState.plugin_result,
          report: finalState.report,
          timestamp: snapshot.metadata?.execution_timestamp || new Date().toISOString(),
        });
        
        setResult(result);
        return result;
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to fetch run detail";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }
    return null;
  }, []);

  // Download a report
  const downloadReport = useCallback(async (reportId: string) => {
    try {
      const apiBase = getApiBase();
      const token = getToken();
      const response = await fetch(`${apiBase}/report/${reportId}`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
      if (response.ok) {
        return await response.blob();
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to download report";
      setError(message);
      throw err;
    }

    return null;
  }, []);

  return {
    result,
    history,
    loading,
    error,
    submitWorkflow,
    fetchHistory,
    fetchRunDetail,
    downloadReport,
    setResult,
  };
}
