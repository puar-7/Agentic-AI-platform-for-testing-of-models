import React, { createContext, useContext, useEffect, useState } from "react";
import { getJson, postJson } from "@/lib/api";

interface User {
  user_id: string;
  username: string;
}

interface AuthContextType {
  user: User | null;
  token: string | null;
  loading: boolean;
  isAuthenticated: boolean;
  login: (username: string, password: string) => Promise<boolean>;
  register: (username: string, password: string) => Promise<boolean>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

interface AuthProviderProps {
  children: React.ReactNode;
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // Initialize auth on mount
  useEffect(() => {
    const initAuth = async () => {
      const savedToken = localStorage.getItem("auth_token");
      if (savedToken) {
        setToken(savedToken);
        try {
          // Fetch user info from backend to verify token
          const userData = await getJson<User>("/auth/me");
          if (userData) {
            setUser(userData);
          } else {
            // Token invalid or expired
            localStorage.removeItem("auth_token");
            setToken(null);
          }
        } catch (error) {
          console.error("Auth initialization failed:", error);
          localStorage.removeItem("auth_token");
          setToken(null);
        }
      }
      setLoading(false);
    };

    initAuth();
  }, []);

  const login = async (username: string, password: string) => {
    try {
      const response = await postJson<{ token: string; user_id: string; username: string }>(
        "/auth/login",
        { username, password }
      );
      if (response && response.token) {
        localStorage.setItem("auth_token", response.token);
        setToken(response.token);
        setUser({ user_id: response.user_id, username: response.username });
        return true;
      }
    } catch (error) {
      console.error("Login failed:", error);
    }
    return false;
  };

  const register = async (username: string, password: string) => {
    try {
      const response = await postJson<{ token: string; user_id: string; username: string }>(
        "/auth/register",
        { username, password }
      );
      if (response && response.token) {
        localStorage.setItem("auth_token", response.token);
        setToken(response.token);
        setUser({ user_id: response.user_id, username: response.username });
        return true;
      }
    } catch (error) {
      console.error("Registration failed:", error);
    }
    return false;
  };

  const logout = () => {
    setUser(null);
    setToken(null);
    localStorage.removeItem("auth_token");
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        loading,
        isAuthenticated: !!token && !!user,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within AuthProvider");
  }
  return context;
}
