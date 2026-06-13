import React from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Download, FileJson, Package, Search, Zap, CheckCircle2, AlertCircle } from "lucide-react";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Streamdown } from "streamdown";
import { WorkflowResult as WorkflowResultType } from "@/hooks/useWorkflow";
import { getApiBase } from "@/lib/api";

interface WorkflowResultProps {
  result: WorkflowResultType;
  onDownloadReport?: (reportId: string) => void;
}

export default function WorkflowResult({
  result,
  onDownloadReport,
}: WorkflowResultProps) {
  const apiBase = getApiBase();

  const renderImage = (url: string, caption: string) => {
    const fullUrl = url.startsWith("http") ? url : `${apiBase}${url}`;
    return (
      <div className="space-y-2">
        <div className="rounded-lg overflow-hidden border bg-muted flex items-center justify-center aspect-square">
          <img
            src={fullUrl}
            alt={caption}
            className="max-h-full object-contain"
            onError={(e) => {
              (e.target as HTMLImageElement).src = 'https://placehold.co/400x400?text=Image+Not+Found';
            }}
          />
        </div>
        <p className="text-xs text-center text-muted-foreground italic">{caption}</p>
      </div>
    );
  };

  const renderBBSection = (bb: any, title: string, icon: React.ReactNode) => {
    const status = bb.status;
    const raw = bb.raw_output || {};

    if (status === "failure") {
      return (
        <Card className="border-destructive/20 bg-destructive/5">
          <CardHeader className="pb-2">
            <CardTitle className="text-lg flex items-center gap-2 text-destructive">
              <AlertCircle size={20} />
              {title} Failed
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-sm font-medium mb-2">{bb.summary}</p>
            {raw.error && (
              <pre className="bg-background/50 p-2 rounded text-xs overflow-x-auto">
                {raw.error}
              </pre>
            )}
          </CardContent>
        </Card>
      );
    }

    return (
      <Card className="border-border shadow-sm">
        <CardHeader className="bg-muted/30 pb-3">
          <CardTitle className="text-lg flex items-center gap-2">
            {icon}
            {title}
          </CardTitle>
        </CardHeader>
        <CardContent className="pt-4 space-y-6">
          {/* Config Summary */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { label: "Dataset", value: raw.dataset_name },
              { label: "Model", value: raw.model_name },
              { label: "Similarity", value: raw.similarity },
              { label: "Explainer", value: raw.explainer },
            ].map((item, i) => (
              <div key={i} className="space-y-1">
                <p className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">{item.label}</p>
                <p className="text-sm font-semibold">{item.value || "—"}</p>
              </div>
            ))}
          </div>

          <hr className="border-border" />

          {/* Metrics */}
          {raw.metrics && (
            <div className="space-y-3">
              <h4 className="text-sm font-bold flex items-center gap-2">
                <Search size={16} className="text-primary" />
                Retrieval Metrics
              </h4>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                {Object.entries(raw.metrics.metrics || raw.metrics).map(([k, v]: [string, any]) => (
                  <div key={k} className="bg-muted/50 p-2 rounded border border-border/50">
                    <p className="text-[10px] font-medium text-muted-foreground uppercase">{k.replace(/_/g, " ")}</p>
                    <p className="text-base font-bold text-primary">
                      {typeof v === "number" ? v.toFixed(4) : String(v)}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* XAI Metrics */}
          {raw.xai_metrics && (
            <div className="space-y-4">
              <h4 className="text-sm font-bold flex items-center gap-2">
                <Zap size={16} className="text-amber-500" />
                XAI Evaluation Metrics
              </h4>
              <div className="space-y-4">
                {Object.entries(raw.xai_metrics).map(([category, data]: [string, any]) => (
                  <div key={category} className="space-y-2">
                    <p className="text-xs font-bold uppercase text-muted-foreground border-l-2 border-amber-500 pl-2">
                      {category}
                    </p>
                    {data.error ? (
                      <p className="text-xs text-muted-foreground italic">{data.error}</p>
                    ) : (
                      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                        {Object.entries(data).map(([k, v]: [string, any]) => (
                          <div key={k} className="bg-amber-500/5 p-2 rounded border border-amber-500/10">
                            <p className="text-[10px] font-medium text-muted-foreground uppercase">{k.replace(/_/g, " ")}</p>
                            <p className="text-sm font-bold text-amber-700 dark:text-amber-400">
                              {typeof v === "number" ? v.toFixed(4) : String(v)}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Images */}
          {raw.images && raw.images.length > 0 && (
            <div className="space-y-4">
              <h4 className="text-sm font-bold flex items-center gap-2">
                <Search size={16} className="text-primary" />
                {raw.explainer || "Explainability"} Samples
              </h4>
              <div className="space-y-6">
                {raw.images.map((img: any, i: number) => (
                  <div key={i} className="space-y-2 border rounded-lg p-3 bg-muted/20">
                    <p className="text-xs font-bold text-foreground">Image: <code className="bg-muted px-1 rounded">{img.image_id || "unknown"}</code></p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      {img.overlay_url && renderImage(img.overlay_url, "Overlay")}
                      {img.heatmap_url && renderImage(img.heatmap_url, "Importance Heatmap")}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    );
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-500">
      {/* Success Banner */}
      <div className="flex items-center justify-between gap-4 bg-green-500/10 border border-green-500/20 p-4 rounded-lg">
        <div className="flex items-center gap-3">
          <CheckCircle2 className="text-green-600" size={24} />
          <div>
            <p className="font-bold text-green-900 dark:text-green-100">Workflow completed successfully</p>
            <p className="text-xs text-green-700 dark:text-green-400">Run ID: {result.run_id}</p>
          </div>
        </div>
        {result.report_available && result.report_id && (
          <Button
            onClick={() => onDownloadReport?.(result.report_id!)}
            size="sm"
            className="gap-2 bg-green-600 hover:bg-green-700 text-white"
          >
            <Download size={16} />
            Download Report
          </Button>
        )}
      </div>

      {/* Accordion Sections for Detailed Results */}
      <Accordion type="multiple" defaultValue={["white-box", "black-box", "report"]} className="space-y-4">
        {/* White-box */}
        {result.white_box && (
          <AccordionItem value="white-box" className="border rounded-lg px-4 bg-card">
            <AccordionTrigger className="hover:no-underline py-4">
              <div className="flex items-center gap-2 font-semibold">
                <Search size={18} className="text-primary" />
                White-box Analysis
              </div>
            </AccordionTrigger>
            <AccordionContent className="pb-4">
              <pre className="bg-muted p-4 rounded-lg overflow-x-auto text-xs font-mono max-h-[400px]">
                {JSON.stringify(result.white_box, null, 2)}
              </pre>
            </AccordionContent>
          </AccordionItem>
        )}

        {/* Black-box */}
        {result.black_box && (
          <div className="py-2">
            {renderBBSection(result.black_box, "Black-box Analysis", <Package size={18} className="text-primary" />)}
          </div>
        )}

        {/* Plugin */}
        {result.plugin && (
          <div className="py-2">
            {renderBBSection(result.plugin, "Plugin Analysis", <Zap size={18} className="text-primary" />)}
          </div>
        )}

        {/* Human Readable Report */}
        {result.report && (
          <AccordionItem value="report" className="border rounded-lg px-4 bg-card">
            <AccordionTrigger className="hover:no-underline py-4">
              <div className="flex items-center gap-2 font-semibold">
                <FileJson size={18} className="text-primary" />
                Workflow Report
              </div>
            </AccordionTrigger>
            <AccordionContent className="pb-4">
              <div className="prose prose-sm dark:prose-invert max-w-none pt-2">
                {result.report.human_readable ? (
                  <Streamdown>{result.report.human_readable}</Streamdown>
                ) : (
                  <pre className="bg-muted p-4 rounded-lg overflow-x-auto text-xs">
                    {JSON.stringify(result.report, null, 2)}
                  </pre>
                )}
              </div>
            </AccordionContent>
          </AccordionItem>
        )}
      </Accordion>
    </div>
  );
}
