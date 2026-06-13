import React, { useState, useEffect } from "react";
import { useAnalysis } from "@/hooks/useAnalysis";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Loader2, Play, RefreshCcw, History as HistoryIcon, Microscope } from "lucide-react";
import AnalysisResult from "@/components/AnalysisResult";
import AnalysisHistory from "@/components/AnalysisHistory";
import DynamicConfigForm from "@/components/DynamicConfigForm";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";

export default function Analysis() {
  const { 
    modules, 
    job, 
    loading, 
    error, 
    submitJob, 
    pollJobStatus, 
    fetchModules,
  } = useAnalysis();

  const [selectedModuleId, setSelectedModuleId] = useState<string>("");
  const [config, setConfig] = useState<any>({});
  const [viewingJob, setViewingJob] = useState<any>(null);

  useEffect(() => {
    fetchModules();
  }, [fetchModules]);

  const selectedModule = modules.find(m => m.name === selectedModuleId);

  const handleRunAnalysis = async (submittedConfig: any) => {
    if (!selectedModuleId) return;
    try {
      // Logic from Python: job_id is stored in state BEFORE polling begins
      const newJobId = await submitJob(selectedModuleId, submittedConfig);
      if (newJobId) {
        setViewingJob(null); // Clear viewing job when starting a new one
        pollJobStatus(newJobId);
      }
    } catch (err) {
      console.error("Failed to run analysis:", err);
    }
  };

  const handleSelectHistoryRun = (historyJob: any) => {
    // Logic from Python: View button displays the run by fetching its status
    setViewingJob(historyJob);
    // If it's not a terminal state, poll for updates
    if (historyJob.status !== "SUCCESS" && historyJob.status !== "FAILURE") {
      pollJobStatus(historyJob.job_id);
    } else if (historyJob.status === "SUCCESS" && !historyJob.result) {
      // If it's success but missing result, we should fetch status once to get result
      pollJobStatus(historyJob.job_id);
    }
  };

  const handleCheckStatus = () => {
    if (job?.job_id) {
      pollJobStatus(job.job_id);
    }
  };

  const activeJob = job || viewingJob;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 h-full">
      <div className="lg:col-span-3 space-y-6">
        <div className="flex items-center justify-between">
          <h2 className="text-2xl font-bold flex items-center gap-2">
            <Microscope className="text-primary" />
            Analysis Mode
          </h2>
          {job && (job.status === "PENDING" || job.status === "STARTED" || job.status === "PROGRESS") && (
            <div className="flex items-center gap-2 text-primary animate-pulse">
              <Loader2 className="animate-spin" size={18} />
              <span className="text-sm font-medium">Job in progress...</span>
            </div>
          )}
        </div>

        {/* Module Selection & Config */}
        <Card>
          <CardHeader>
            <CardTitle className="text-lg">Configuration</CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-2">
              <label className="text-sm font-medium">Select Analysis Module</label>
              <Select onValueChange={setSelectedModuleId} value={selectedModuleId}>
                <SelectTrigger>
                  <SelectValue placeholder="Choose a module..." />
                </SelectTrigger>
                <SelectContent>
                  {modules.map((m) => (
                    <SelectItem key={m.name} value={m.name}>
                      {m.display_name || m.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {selectedModule && (
                <p className="text-xs text-muted-foreground mt-1 italic">
                  {selectedModule.description}
                </p>
              )}
            </div>

            {selectedModule && (
              <DynamicConfigForm 
                schema={selectedModule.input_schema} 
                onSubmit={handleRunAnalysis}
                loading={loading}
              />
            )}

            {!selectedModule && (
               <Button 
               onClick={handleRunAnalysis} 
               disabled={!selectedModuleId || loading}
               className="w-full gap-2"
             >
               {loading ? <Loader2 className="animate-spin" size={18} /> : <Play size={18} />}
               Run Analysis
             </Button>
            )}
          </CardContent>
        </Card>

        {/* Job Status & Results */}
        {activeJob && (
          <div className="space-y-6">
            <div className="flex items-center justify-between border-b pb-2">
              <h3 className="text-xl font-semibold">Results</h3>
              {activeJob.status === "FAILURE" && (
                <Button variant="outline" size="sm" onClick={handleCheckStatus} className="gap-2">
                  <RefreshCcw size={16} />
                  Check Status
                </Button>
              )}
            </div>

            {activeJob.status === "FAILURE" && (
              <Alert variant="destructive">
                <AlertTitle>Analysis Failed</AlertTitle>
                <AlertDescription>
                  {activeJob.error || "An unknown error occurred during analysis."}
                </AlertDescription>
              </Alert>
            )}

            {activeJob.status === "SUCCESS" && (
              <AnalysisResult job={activeJob} />
            )}
            
            {(activeJob.status === "PENDING" || activeJob.status === "STARTED" || activeJob.status === "PROGRESS") && (
               <Card className="p-8 text-center border-dashed">
                 <Loader2 className="animate-spin mx-auto mb-4 text-primary" size={32} />
                 <p className="text-lg font-medium">Analysis is running...</p>
                 <p className="text-sm text-muted-foreground mt-1">Status: {activeJob.status}</p>
               </Card>
            )}
          </div>
        )}

        {/* Empty State */}
        {!activeJob && !loading && (
          <Card className="p-8 text-center border-dashed">
            <p className="text-muted-foreground italic">
              Select a module and configure it to start your analysis.
            </p>
          </Card>
        )}

        {error && (
          <Alert variant="destructive">
            <AlertTitle>Error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
      </div>

      {/* History Sidebar */}
      <div className="lg:col-span-1 space-y-6">
        <Card className="h-full flex flex-col border-sidebar-border">
          <CardHeader className="border-b bg-muted/30">
            <CardTitle className="text-lg flex items-center gap-2">
              <HistoryIcon size={18} />
              Analysis History
            </CardTitle>
          </CardHeader>
          <CardContent className="p-0 flex-1 overflow-hidden">
             <AnalysisHistory onSelectRun={handleSelectHistoryRun} />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
