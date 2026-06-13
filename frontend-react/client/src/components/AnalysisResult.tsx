import React from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Download, FileText, BarChart3, Info, CheckCircle2 } from "lucide-react";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Streamdown } from "streamdown";

interface AnalysisResultProps {
  job: any;
}

export default function AnalysisResult({ job }: AnalysisResultProps) {
  const result = job?.result || {};
  const summary = result?.summary || {};
  const jobId = job?.job_id || "";
  const API_BASE = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

  const handleDownload = () => {
    const url = `${API_BASE}/analysis/report/${jobId}`;
    const token = localStorage.getItem("auth_token");
    
    // Create a temporary link to trigger download with auth
    fetch(url, {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    })
      .then(resp => resp.blob())
      .then(blob => {
        const link = document.createElement('a');
        link.href = window.URL.createObjectURL(blob);
        link.download = `analysis_report_${jobId.substring(0, 8)}.docx`;
        link.click();
      })
      .catch(err => console.error("Download failed:", err));
  };

  if (!result || Object.keys(result).length === 0) {
    return (
      <Card className="p-4">
        <p className="text-sm text-muted-foreground">No analysis result data available.</p>
      </Card>
    );
  }

  return (
    <div className="space-y-6 animate-in fade-in duration-500">
      {/* Download Button */}
      <div className="flex justify-end">
        <Button onClick={handleDownload} className="gap-2">
          <Download size={18} />
          Download Analysis Report (.docx)
        </Button>
      </div>

      {/* Stats Header - Metric row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Card className="bg-primary/5 border-primary/20">
          <CardContent className="pt-6">
            <div className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Pairs Requested</div>
            <div className="text-3xl font-bold mt-1">{result.pairs_requested ?? "?"}</div>
          </CardContent>
        </Card>
        <Card className="bg-green-500/5 border-green-500/20">
          <CardContent className="pt-6">
            <div className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Pairs Processed</div>
            <div className="text-3xl font-bold mt-1 text-green-600 dark:text-green-400">{result.pairs_processed ?? "?"}</div>
          </CardContent>
        </Card>
        <Card className="bg-amber-500/5 border-amber-500/20">
          <CardContent className="pt-6">
            <div className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Pairs Skipped</div>
            <div className="text-3xl font-bold mt-1 text-amber-600 dark:text-amber-400">{result.pairs_skipped ?? "?"}</div>
          </CardContent>
        </Card>
      </div>

      {/* Main Analysis Content */}
      <div className="space-y-4">
        {/* LLM Analytical Assessment */}
        {summary.llm_analysis && (
          <Card className="border-primary/20 shadow-sm">
            <CardHeader className="bg-primary/5 pb-3">
              <CardTitle className="text-lg flex items-center gap-2">
                <Info className="text-primary" size={20} />
                🤖 LLM Analytical Assessment
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-4">
              <div className="prose prose-sm dark:prose-invert max-w-none">
                <Streamdown>{summary.llm_analysis}</Streamdown>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Expandable Sections */}
        <Accordion type="multiple" defaultValue={["assessment"]} className="w-full space-y-4">
          {/* Per-Model Summary */}
          {summary.per_model_summary && (
            <AccordionItem value="models" className="border rounded-lg px-4 bg-card">
              <AccordionTrigger className="hover:no-underline py-4">
                <div className="flex items-center gap-2 font-semibold">
                  <BarChart3 size={18} className="text-primary" />
                  Per-Model Summary
                </div>
              </AccordionTrigger>
              <AccordionContent className="pb-4">
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left border-collapse">
                    <thead>
                      <tr className="border-b bg-muted/50">
                        {Object.keys(summary.per_model_summary[0] || {}).map(key => (
                          <th key={key} className="p-2 font-medium capitalize">{key.replace(/_/g, ' ')}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {summary.per_model_summary.map((row: any, i: number) => (
                        <tr key={i} className="border-b hover:bg-muted/30">
                          {Object.values(row).map((val: any, j) => (
                            <td key={j} className="p-2">{String(val)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </AccordionContent>
            </AccordionItem>
          )}

          {/* Region-Level Breakdown */}
          {summary.region_breakdown && (
            <AccordionItem value="regions" className="border rounded-lg px-4 bg-card">
              <AccordionTrigger className="hover:no-underline py-4">
                <div className="flex items-center gap-2 font-semibold">
                  <FileText size={18} className="text-primary" />
                  Region-Level Breakdown
                </div>
              </AccordionTrigger>
              <AccordionContent className="pb-4">
                <div className="overflow-x-auto">
                   <table className="w-full text-sm text-left border-collapse">
                    <thead>
                      <tr className="border-b bg-muted/50">
                        {Object.keys(summary.region_breakdown[0] || {}).map(key => (
                          <th key={key} className="p-2 font-medium capitalize">{key.replace(/_/g, ' ')}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {summary.region_breakdown.map((row: any, i: number) => (
                        <tr key={i} className="border-b hover:bg-muted/30">
                          {Object.values(row).map((val: any, j) => (
                            <td key={j} className="p-2">{String(val)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </AccordionContent>
            </AccordionItem>
          )}

          {/* Attribute Distribution */}
          {summary.attribute_distribution && (
            <AccordionItem value="attributes" className="border rounded-lg px-4 bg-card">
              <AccordionTrigger className="hover:no-underline py-4">
                <div className="flex items-center gap-2 font-semibold">
                  <BarChart3 size={18} className="text-primary" />
                  Attribute Distribution
                </div>
              </AccordionTrigger>
              <AccordionContent className="pb-4">
                <div className="overflow-x-auto">
                   <table className="w-full text-sm text-left border-collapse">
                    <thead>
                      <tr className="border-b bg-muted/50">
                        {Object.keys(summary.attribute_distribution[0] || {}).map(key => (
                          <th key={key} className="p-2 font-medium capitalize">{key.replace(/_/g, ' ')}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {summary.attribute_distribution.map((row: any, i: number) => (
                        <tr key={i} className="border-b hover:bg-muted/30">
                          {Object.values(row).map((val: any, j) => (
                            <td key={j} className="p-2">{String(val)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </AccordionContent>
            </AccordionItem>
          )}

          {/* Visualizations */}
          {summary.visualizations && summary.visualizations.length > 0 && (
            <AccordionItem value="visuals" className="border rounded-lg px-4 bg-card">
              <AccordionTrigger className="hover:no-underline py-4">
                <div className="flex items-center gap-2 font-semibold">
                  <BarChart3 size={18} className="text-primary" />
                  Visualizations ({summary.visualizations.length} groups)
                </div>
              </AccordionTrigger>
              <AccordionContent className="pb-4">
                <div className="space-y-8">
                  {summary.visualizations.map((group: any, idx: number) => (
                    <div key={idx} className="space-y-3">
                      <h4 className="font-bold text-base border-l-4 border-primary pl-2">{group.title}</h4>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        {group.images?.map((img: any, i: number) => (
                          <div key={i} className="space-y-2">
                            <div className="rounded-lg overflow-hidden border bg-muted flex items-center justify-center aspect-video">
                              <img 
                                src={`${API_BASE}${img.url}`} 
                                alt={img.caption}
                                className="max-h-full object-contain"
                                onError={(e) => {
                                  (e.target as HTMLImageElement).src = 'https://placehold.co/600x400?text=Image+Not+Found';
                                }}
                              />
                            </div>
                            <p className="text-xs text-center text-muted-foreground italic">{img.caption}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </AccordionContent>
            </AccordionItem>
          )}
        </Accordion>

        {/* Conclusion */}
        {summary.conclusion && (
          <Card className="border-green-500/20 bg-green-500/5">
            <CardContent className="pt-6">
              <h4 className="font-bold text-lg mb-2 flex items-center gap-2">
                <CheckCircle2 className="text-green-600" size={20} />
                Conclusion
              </h4>
              <div className="prose prose-sm dark:prose-invert max-w-none">
                <Streamdown>{summary.conclusion}</Streamdown>
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
