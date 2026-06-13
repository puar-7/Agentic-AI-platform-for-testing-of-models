import React from "react";
import { useChatHistory } from "@/hooks/useChatHistory";
import { useLocation } from "wouter";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { MessageSquare, Trash2, Loader2, Plus } from "lucide-react";

export default function ChatHistorySidebar() {
  const { sessions, loading, deleteSession, refreshSessions } = useChatHistory();
  const [location, setLocation] = useLocation();

  const handleSessionClick = (sessionId: string) => {
    setLocation(`/chat/${sessionId}`);
  };

  const handleNewChat = () => {
    setLocation("/chat");
  };

  const handleDelete = async (e: React.MouseEvent, sessionId: string) => {
    e.stopPropagation();
    if (confirm("Are you sure you want to delete this chat?")) {
      await deleteSession(sessionId);
      if (location === `/chat/${sessionId}`) {
        setLocation("/chat");
      }
    }
  };

  return (
    <div className="flex flex-col h-full bg-sidebar border-r border-sidebar-border w-64">
      <div className="p-4 border-b border-sidebar-border">
        <Button 
          onClick={handleNewChat} 
          className="w-full justify-start gap-2" 
          variant="outline"
        >
          <Plus size={16} />
          New Chat
        </Button>
      </div>
      
      <div className="flex-1 overflow-hidden flex flex-col">
        <div className="p-4 pb-2">
          <h3 className="text-xs font-semibold text-sidebar-foreground/60 uppercase tracking-wider">
            Recent Chats
          </h3>
        </div>
        
        <ScrollArea className="flex-1 px-2">
          {loading && sessions.length === 0 ? (
            <div className="flex items-center justify-center p-4">
              <Loader2 className="animate-spin text-sidebar-foreground/40" size={20} />
            </div>
          ) : sessions.length === 0 ? (
            <div className="p-4 text-center text-sm text-sidebar-foreground/40">
              No recent chats
            </div>
          ) : (
            <div className="space-y-1 py-2">
              {sessions.map((session) => (
                <div
                  key={session.session_id}
                  onClick={() => handleSessionClick(session.session_id)}
                  className={`group flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-colors ${
                    location === `/chat/${session.session_id}`
                      ? "bg-sidebar-primary text-sidebar-primary-foreground"
                      : "text-sidebar-foreground hover:bg-sidebar-accent"
                  }`}
                >
                  <MessageSquare size={16} className="shrink-0" />
                  <span className="flex-1 truncate text-sm font-medium">
                    {session.title || "New Chat"}
                  </span>
                  <button
                    onClick={(e) => handleDelete(e, session.session_id)}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:text-destructive transition-opacity"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </ScrollArea>
      </div>
    </div>
  );
}
