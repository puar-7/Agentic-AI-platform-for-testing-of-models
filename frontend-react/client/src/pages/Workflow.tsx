import React, { useState } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Loader2, Play, Settings, History as HistoryIcon } from "lucide-react";
import { useWorkflow } from "@/hooks/useWorkflow";
import WorkflowResult from "@/components/WorkflowResult";
import WorkflowHistory from "@/components/WorkflowHistory";

export default function Workflow() {
  const [configText, setConfigText] = useState("");
  const { result, loading, error, submitWorkflow, downloadReport, fetchHistory, fetchRunDetail, setResult } =
    useWorkflow();

  const handleSubmit = async () => {
    if (!configText.trim()) {
      alert("Please enter a workflow configuration");
      return;
    }

    try {
      await submitWorkflow(configText);
    } catch (err) {
      console.error("Workflow submission failed:", err);
    }
  };

  const handleDownloadReport = async (reportId: string) => {
    try {
      const blob = await downloadReport(reportId);
      if (blob) {
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `report-${reportId}.docx`;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
      }
    } catch (err) {
      console.error("Download failed:", err);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 h-full">
      {/* Main Content */}
      <div className="lg:col-span-3 space-y-6">
        <div className="flex items-center justify-between">
          <h2 className="text-2xl font-bold flex items-center gap-2">
            <Settings className="text-primary" />
            Workflow Mode
          </h2>
          {loading && (
            <div className="flex items-center gap-2 text-primary animate-pulse">
              <Loader2 className="animate-spin" size={18} />
              <span className="text-sm font-medium">Running workflow...</span>
            </div>
          )}
        </div>

        {/* Configuration Input */}
        <Card>
          <CardContent className="pt-6 space-y-4">
            <div className="prose prose-sm dark:prose-invert max-w-none text-muted-foreground mb-4">
              <p>Enter the workflow configuration <strong>in plain text</strong>, following this format:</p>
              <pre className="bg-muted p-3 rounded text-xs">
                dataset name - CELEBA{"\n"}
                model name - RESNET{"\n"}
                execution mode - white | black | both
              </pre>
              <p className="text-xs italic">Supported datasets: <code>CELEBA</code>, <code>VGGFACE2</code>, <code>DIGIFACE</code>. Supported models: <code>RESNET</code>, <code>FACENET</code>.</p>
            </div>

            <textarea
              value={configText}
              onChange={(e) => setConfigText(e.target.value)}
              placeholder={"dataset name - CELEBA\nmodel name - RESNET\nexecution mode - black"}
              className="w-full h-48 px-4 py-3 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground resize-none font-mono text-sm focus:ring-2 focus:ring-primary/20 outline-none transition-all"
              disabled={loading}
            />

            <div className="flex justify-end">
              <Button
                onClick={handleSubmit}
                disabled={loading || !configText.trim()}
                className="gap-2 px-8"
              >
                {loading ? (
                  <>
                    <Loader2 size={18} className="animate-spin" />
                    Executing...
                  </>
                ) : (
                  <>
                    <Play size={18} />
                    Run Workflow
                  </>
                )}
              </Button>
            </div>

            {error && (
              <div className="p-3 rounded bg-destructive/10 border border-destructive/20 text-destructive text-sm font-medium">
                Error: {error}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Results */}
        {result && (
          <div className="space-y-4">
            <div className="flex items-center gap-2 border-b pb-2">
              <h3 className="text-xl font-semibold">Results</h3>
            </div>
            <WorkflowResult
              result={result}
              onDownloadReport={handleDownloadReport}
            />
          </div>
        )}

        {/* Empty State */}
        {!result && !loading && (
          <Card className="p-12 text-center border-dashed bg-muted/20">
            <div className="mx-auto w-12 h-12 rounded-full bg-muted flex items-center justify-center mb-4">
              <Settings className="text-muted-foreground" size={24} />
            </div>
            <h3 className="text-lg font-medium text-foreground">No workflow results yet</h3>
            <p className="text-sm text-muted-foreground max-w-xs mx-auto mt-1">
              Enter a configuration and click "Run Workflow" to start the analysis pipeline.
            </p>
          </Card>
        )}
      </div>

      {/* Sidebar - History */}
      <div className="lg:col-span-1">
        <div className="sticky top-0 space-y-4">
          <div className="flex items-center gap-2 px-1">
            <HistoryIcon size={18} className="text-muted-foreground" />
            <h3 className="font-semibold text-foreground">Past Workflow Runs</h3>
          </div>
          <WorkflowHistory onSelectRun={(run) => {
            // If the history item contains the full result, display it
            if (run.result || run.white_box || run.black_box) {
              setResult(run);
            } else {
              // Otherwise, fetch it by run_id
              fetchRunDetail(run.run_id);
            }
          }} />
        </div>
      </div>
    </div>
  );
}
