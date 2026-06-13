import React from "react";
import { useLocation } from "wouter";
import { useTheme } from "@/contexts/ThemeContext";
import { useAuth } from "@/contexts/AuthContext";
import { Button } from "@/components/ui/button";
import { Moon, Sun, LogOut, MessageSquare, Settings, BarChart3 } from "lucide-react";
import ChatHistorySidebar from "./ChatHistorySidebar";

interface AppLayoutProps {
  children: React.ReactNode;
}

export default function AppLayout({ children }: AppLayoutProps) {
  const [location, setLocation] = useLocation();
  const { theme, toggleTheme } = useTheme();
  const { user, logout } = useAuth();

  const modes = [
    { label: "Chat", path: "/chat", Icon: MessageSquare },
    { label: "Workflow", path: "/workflow", Icon: Settings },
    { label: "Analysis", path: "/analysis", Icon: BarChart3 },
  ];

  const currentMode = location.startsWith("/chat") ? "/chat" : location;

  return (
    <div className="flex flex-col h-screen bg-background text-foreground">
      {/* Top Navigation Bar */}
      <header className="h-16 border-b border-border bg-card flex items-center justify-between px-6 shrink-0">
        <div className="flex items-center gap-8">
          <h1 
            className="text-xl font-bold text-primary cursor-pointer" 
            onClick={() => setLocation("/")}
          >
            Agentic AI
          </h1>
          
          <nav className="flex items-center gap-1">
            {modes.map((mode) => {
              const Icon = mode.Icon;
              return (
                <button
                  key={mode.path}
                  onClick={() => setLocation(mode.path)}
                  className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${
                    currentMode === mode.path
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:bg-accent hover:text-accent-foreground"
                  }`}
                >
                  <Icon className="mr-2 inline-block h-4 w-4 align-[-2px]" />
                  {mode.label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-4">
          {user && (
            <span className="text-sm text-muted-foreground mr-2">
              Welcome, <span className="font-semibold text-foreground">{user.username}</span>
            </span>
          )}
          
          <Button
            variant="ghost"
            size="icon"
            onClick={toggleTheme}
            className="text-muted-foreground"
          >
            {theme === "dark" ? <Sun size={20} /> : <Moon size={20} />}
          </Button>

          <Button
            variant="ghost"
            size="icon"
            onClick={logout}
            className="text-muted-foreground hover:text-destructive"
            title="Logout"
          >
            <LogOut size={20} />
          </Button>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar for Chat History - Only visible on Chat pages */}
        {location.startsWith("/chat") || location === "/" ? (
          <ChatHistorySidebar />
        ) : null}

        {/* Main Content Area */}
        <main className="flex-1 overflow-auto bg-background">
          <div className="h-full p-6">
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
