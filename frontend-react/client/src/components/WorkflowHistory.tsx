import { useEffect } from "react";
import { Card } from "@/components/ui/card";
import { Loader2, Clock } from "lucide-react";
import { useWorkflow } from "@/hooks/useWorkflow";

interface WorkflowHistoryProps {
  onSelectRun?: (run: any) => void;
}

export default function WorkflowHistory({ onSelectRun }: WorkflowHistoryProps) {
  const { history, loading, fetchHistory } = useWorkflow();

  useEffect(() => {
    fetchHistory(15);
  }, [fetchHistory]);

  if (loading && history.length === 0) {
    return (
      <Card className="p-4">
        <div className="flex items-center justify-center gap-2 text-muted-foreground">
          <Loader2 size={16} className="animate-spin" />
          <span className="text-sm">Loading history...</span>
        </div>
      </Card>
    );
  }

  if (history.length === 0) {
    return (
      <Card className="p-4">
        <p className="text-sm text-muted-foreground text-center">
          No workflow runs yet
        </p>
      </Card>
    );
  }

  return (
    <Card className="p-4">
      <h3 className="font-semibold text-foreground mb-3 flex items-center gap-2">
        <Clock size={16} />
        Recent Runs
      </h3>

      <div className="space-y-2 max-h-[500px] overflow-y-auto">
        {history.map((run) => (
          <button
            key={run.run_id}
            onClick={() => onSelectRun?.(run)}
            className="w-full text-left p-3 rounded-lg bg-background hover:bg-accent/50 transition-colors border border-border"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-foreground truncate">
                  {run.dataset_name} • {run.model_name}
                </p>
                <p className="text-xs text-muted-foreground">
                  {new Date(run.timestamp).toLocaleString()}
                </p>
              </div>
              <span
                className={`text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded whitespace-nowrap ${
                  run.status === "SUCCESS"
                    ? "bg-green-500/10 text-green-600 border border-green-500/20"
                    : run.status === "FAILURE"
                      ? "bg-red-500/10 text-red-600 border border-red-500/20"
                      : "bg-amber-500/10 text-amber-600 border border-amber-500/20"
                }`}
              >
                {run.status}
              </span>
            </div>
          </button>
        ))}
      </div>
    </Card>
  );
}
