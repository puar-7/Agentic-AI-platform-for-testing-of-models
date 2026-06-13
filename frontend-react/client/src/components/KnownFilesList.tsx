import React, { useEffect } from "react";
import { Card } from "@/components/ui/card";
import { FileText, Loader2 } from "lucide-react";
import { Document, useDocuments } from "@/hooks/useDocuments";

interface KnownFilesListProps {
  sessionId?: string;
  persistent?: boolean;
  refreshTrigger?: number;
  localDocuments?: Document[];
}

export default function KnownFilesList({
  sessionId,
  persistent = false,
  refreshTrigger = 0,
  localDocuments = [],
}: KnownFilesListProps) {
  const { documents, loading, fetchDocuments } = useDocuments();

  useEffect(() => {
    fetchDocuments(sessionId, persistent);
  }, [sessionId, persistent, refreshTrigger, fetchDocuments]);

  const mergedDocuments = [...documents];
  for (const doc of localDocuments) {
    if (!mergedDocuments.some((existing) => existing.filename === doc.filename)) {
      mergedDocuments.push(doc);
    }
  }

  return (
    <Card className="p-4 bg-card">
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-foreground">Known Files</h3>
          {loading && <Loader2 size={16} className="animate-spin" />}
        </div>

        {mergedDocuments.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            {loading ? "Loading..." : "No documents uploaded yet"}
          </p>
        ) : (
          <div className="space-y-2">
            {mergedDocuments.map((doc) => (
              <div
                key={doc.filename}
                className="flex items-center gap-3 p-2 rounded-lg bg-background/50 hover:bg-background transition-colors"
              >
                <FileText size={16} className="text-muted-foreground flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium text-foreground truncate">
                    {doc.filename}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {(doc.size / 1024).toFixed(1)} KB
                    {doc.persistent && " • Persistent"}
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </Card>
  );
}
