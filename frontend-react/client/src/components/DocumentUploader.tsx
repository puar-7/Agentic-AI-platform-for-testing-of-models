import React, { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Upload, AlertCircle, CheckCircle, Loader2 } from "lucide-react";
import { UploadResult, useDocuments } from "@/hooks/useDocuments";

interface DocumentUploaderProps {
  sessionId?: string;
  persistent?: boolean;
  onUploadComplete?: (result: UploadResult | null) => void;
}

const POLL_INTERVAL_MS = 3000;
const MAX_POLLS = 200; // ~10 min safety cap so we never poll forever

export default function DocumentUploader({
  sessionId,
  persistent = false,
  onUploadComplete,
}: DocumentUploaderProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const pollCountRef = useRef(0);

  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [pendingCount, setPendingCount] = useState(0);

  const { uploadDocuments, checkUploadStatus } = useDocuments();

  const stopPolling = () => {
    if (pollingRef.current) {
      clearInterval(pollingRef.current);
      pollingRef.current = null;
    }
  };

  // Stop polling if the component unmounts mid-indexing
  useEffect(() => {
    return () => stopPolling();
  }, []);

  /**
   * Kafka async path: the backend accepted the files and queued them
   * for background indexing. Poll /upload-status until every event
   * reaches a terminal state (indexed | failed), then fire
   * onUploadComplete again with the resolved result so the page can
   * add the files to the list and refresh.
   */
  const startStatusPolling = (result: UploadResult) => {
    stopPolling();
    pollCountRef.current = 0;
    setPendingCount(result.eventIds.length);

    pollingRef.current = setInterval(async () => {
      pollCountRef.current += 1;

      const events = await checkUploadStatus(result.eventIds);
      const indexedNow = events.filter((e) => e.status === "indexed");
      const failedNow = events.filter((e) => e.status === "failed");
      const done = indexedNow.length + failedNow.length;
      const stillPending = result.eventIds.length - done;

      setPendingCount(Math.max(stillPending, 0));

      if (stillPending <= 0 || pollCountRef.current >= MAX_POLLS) {
        stopPolling();
        setPendingCount(0);

        const finalResult: UploadResult = {
          ...result,
          indexed: result.indexed + indexedNow.length,
          queued: 0,
          failed: result.failed + failedNow.length,
          details: {
            ...result.details,
            indexed: [
              ...result.details.indexed,
              ...indexedNow.map((e) => e.filename),
            ],
            queued: [],
            failed: [
              ...result.details.failed,
              ...failedNow.map((e) => `${e.filename}: ${e.error || "indexing failed"}`),
            ],
          },
        };

        setUploadResult(finalResult);
        onUploadComplete?.(finalResult);
      }
    }, POLL_INTERVAL_MS);
  };

  const handleFileSelect = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = event.currentTarget.files;
    if (!files || files.length === 0) return;

    setUploading(true);
    try {
      const fileArray = Array.from(files);
      const result = await uploadDocuments(fileArray, sessionId, persistent);
      setUploadResult(result);
      onUploadComplete?.(result);

      if (result && result.eventIds.length > 0) {
        startStatusPolling(result);
      }
    } catch (error) {
      console.error("Upload failed:", error);
    } finally {
      setUploading(false);
      // Reset input
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  return (
    <Card className="p-4 bg-card">
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <Upload size={18} className="text-muted-foreground" />
          <h3 className="font-semibold text-foreground">Upload Documents</h3>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.txt,.docx,.doc,.xlsx,.pptx,.zip"
          onChange={handleFileSelect}
          disabled={uploading}
          className="hidden"
        />

        <Button
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
          variant="outline"
          className="w-full"
        >
          {uploading ? "Uploading..." : "Browse Files"}
        </Button>

        <p className="text-xs text-muted-foreground">
          Supported: PDF, TXT, DOCX, XLSX, PPTX, ZIP archives
        </p>

        {/* Upload Result */}
        {uploadResult && (
          <div className="space-y-2 pt-2 border-t border-border">
            {pendingCount > 0 && (
              <div className="flex items-center gap-1 text-sm text-blue-600">
                <Loader2 size={16} className="animate-spin" />
                <span>{pendingCount} processing in background...</span>
              </div>
            )}

            {uploadResult.indexed > 0 && (
              <div className="flex items-center gap-1 text-sm text-green-600">
                <CheckCircle size={16} />
                <span>{uploadResult.indexed} indexed</span>
              </div>
            )}

            {uploadResult.skipped > 0 && (
              <p className="text-xs text-yellow-600">
                {uploadResult.skipped} skipped (duplicates)
              </p>
            )}

            {uploadResult.unsupported > 0 && (
              <p className="text-xs text-orange-600">
                {uploadResult.unsupported} unsupported format
              </p>
            )}

            {uploadResult.failed > 0 && (
              <div className="flex items-center gap-1 text-xs text-red-600">
                <AlertCircle size={14} />
                <span>{uploadResult.failed} failed</span>
              </div>
            )}
          </div>
        )}
      </div>
    </Card>
  );
}