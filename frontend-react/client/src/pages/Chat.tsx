import React, { useState, useEffect, useRef } from "react";
import { useRoute } from "wouter";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Loader2, Plus, Send, ShieldAlert, History } from "lucide-react";
import { useChat } from "@/hooks/useChat";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import ModelSelector from "@/components/ModelSelector";
import ChatMessage from "@/components/ChatMessage";
import DocumentUploader from "@/components/DocumentUploader";
import KnownFilesList from "@/components/KnownFilesList";
import { Document, UploadResult } from "@/hooks/useDocuments";

export default function Chat() {
  const [match, params] = useRoute("/chat/:sessionId");
  const sessionId = params?.sessionId;

  const [selectedModel, setSelectedModel] = useState<string>("");
  const [inputValue, setInputValue] = useState("");
  const [persistentStorage, setPersistentStorage] = useState(true);
  const [refreshDocuments, setRefreshDocuments] = useState(0);
  const [localDocuments, setLocalDocuments] = useState<Document[]>([]);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const { session, loading, error, fetchSession, createSession, sendMessage, clearHistory } =
    useChat();

  // Load existing session if sessionId changes in URL
  useEffect(() => {
    if (sessionId) {
      fetchSession(sessionId);
    } else {
      clearHistory();
    }
  }, [sessionId, fetchSession, clearHistory]);

  // Initialize session when model is selected for a new chat
  useEffect(() => {
    if (selectedModel && !session && !sessionId) {
      createSession(selectedModel, persistentStorage);
    }
  }, [selectedModel, session, sessionId, createSession, persistentStorage]);

  // Auto-scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [session?.messages]);

  const handleSendMessage = async () => {
    if (!inputValue.trim() || !selectedModel || loading) return;

    const message = inputValue;
    setInputValue("");

    try {
      await sendMessage(message, selectedModel);
    } catch (err) {
      console.error("Failed to send message:", err);
    }
  };

  const handleNewConversation = async () => {
    window.location.href = "/chat";
  };

  const handleUploadComplete = (result: UploadResult | null) => {
    if (result?.details.indexed.length) {
      const uploadedAt = new Date().toISOString();
      setLocalDocuments((prev) => {
        const next = [...prev];
        for (const filename of result.details.indexed) {
          if (!next.some((doc) => doc.filename === filename)) {
            next.push({
              filename,
              size: 0,
              uploaded_at: uploadedAt,
              persistent: persistentStorage,
            });
          }
        }
        return next;
      });
    }
    setRefreshDocuments((prev) => prev + 1);
  };

  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 h-full">
      {/* Main Chat Area */}
      <div className="lg:col-span-3 flex flex-col gap-4">
        {/* Header with Model Selector and Toggles */}
        <Card className="p-4 bg-card/50 backdrop-blur-sm border-border">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-6 flex-1 min-w-0">
              <div className="flex items-center gap-3">
                <Label className="font-semibold text-foreground whitespace-nowrap">
                  Model:
                </Label>
                <ModelSelector value={selectedModel} onChange={setSelectedModel} />
              </div>

              <div className="flex items-center gap-6 border-l pl-6 border-border">
                <div className="flex items-center gap-2">
                  <Switch 
                    id="persistent-mode" 
                    checked={persistentStorage}
                    onCheckedChange={setPersistentStorage}
                    disabled={!!session?.messages.length}
                  />
                  <Label htmlFor="persistent-mode" className="text-sm font-medium cursor-pointer">
                    Save Chat History
                  </Label>
                </div>
                
                {!persistentStorage && (
                  <div className="flex items-center gap-1.5 text-amber-500 bg-amber-500/10 px-2 py-1 rounded text-xs font-medium">
                    <ShieldAlert size={14} />
                    Temporary Memory Mode
                  </div>
                )}
              </div>
            </div>
            
            <Button
              onClick={handleNewConversation}
              variant="outline"
              size="sm"
              className="gap-2"
            >
              <Plus size={16} />
              New Chat
            </Button>
          </div>
        </Card>

        {/* Chat Messages Area */}
        <Card className="flex-1 p-4 overflow-y-auto bg-card flex flex-col relative border-border">
          {!session ? (
            <div className="flex-1 flex items-center justify-center">
              <div className="text-center max-w-sm">
                <div className="bg-primary/10 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4 text-primary">
                  <History size={32} />
                </div>
                <p className="text-lg font-semibold text-foreground mb-2">
                  Ready to assist
                </p>
                <p className="text-sm text-muted-foreground">
                  Select a model and choose your memory preference to start a conversation.
                </p>
              </div>
            </div>
          ) : session.messages.length === 0 ? (
            <div className="flex-1 flex items-center justify-center">
              <div className="text-center">
                <p className="text-sm text-muted-foreground">
                  Start typing to begin the conversation...
                </p>
              </div>
            </div>
          ) : (
            <>
              <div className="space-y-4 flex-1">
                {session.messages.map((msg, idx) => (
                  <ChatMessage key={idx} message={msg} />
                ))}
              </div>
              <div ref={messagesEndRef} />
            </>
          )}
        </Card>

        {/* Input Area */}
        <Card className="p-4 border-border">
          <div className="flex gap-2">
            <input
              type="text"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Type your message..."
              disabled={!session || loading}
              className="flex-1 px-4 py-2 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/50 disabled:opacity-50"
            />
            <Button
              onClick={handleSendMessage}
              disabled={!session || loading || !inputValue.trim()}
              className="gap-2 px-6"
            >
              {loading ? (
                <Loader2 size={16} className="animate-spin" />
              ) : (
                <Send size={16} />
              )}
              Send
            </Button>
          </div>

          {error && (
            <p className="mt-2 text-sm text-destructive font-medium">{error}</p>
          )}
        </Card>
      </div>

      {/* Sidebar - Documents */}
      <div className="lg:col-span-1 flex flex-col gap-4 overflow-y-auto">
        <DocumentUploader
          sessionId={session?.session_id}
          persistent={persistentStorage}
          onUploadComplete={handleUploadComplete}
        />

        <KnownFilesList
          sessionId={session?.session_id}
          persistent={persistentStorage}
          refreshTrigger={refreshDocuments}
          localDocuments={localDocuments}
        />
      </div>
    </div>
  );
}
