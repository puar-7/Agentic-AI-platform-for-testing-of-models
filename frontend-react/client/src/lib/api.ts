/**
 * API Client for Agentic AI Backend
 * 
 * Handles:
 * - Base URL configuration (local dev or Docker)
 * - JWT token management (from localStorage)
 * - Authenticated requests with Authorization header
 * - Error handling and graceful degradation
 */

const API_BASE = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

/**
 * Get the stored JWT token from localStorage
 */
export function getToken(): string | null {
  return localStorage.getItem("auth_token");
}

/**
 * Get authorization headers with JWT token
 */
function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem("auth_token");
  if (token) {
    return { Authorization: `Bearer ${token}` };
  }
  return {};
}

/**
 * Authenticated GET request
 */
export async function getJson<T = any>(
  endpoint: string,
  params?: Record<string, string | number | boolean>
): Promise<T | null> {
  try {
    const url = new URL(`${API_BASE}${endpoint}`);
    
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        url.searchParams.append(key, String(value));
      });
    }

    const response = await fetch(url.toString(), {
      headers: {
        ...getAuthHeaders(),
      },
      signal: AbortSignal.timeout(30000),
    });

    if (response.ok) {
      return await response.json();
    }
    
    if (response.status === 401) {
      // Handle unauthorized - potentially clear token and redirect
      localStorage.removeItem("auth_token");
    }

    console.error(`GET ${endpoint} failed:`, response.status);
    return null;
  } catch (error) {
    console.error(`GET ${endpoint} error:`, error);
    return null;
  }
}

/**
 * Authenticated POST request with JSON body
 */
export async function postJson<T = any>(
  endpoint: string,
  payload: any
): Promise<T | null> {
  try {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(1800000), // 30 minutes for long-running operations
    });

    if (response.ok) {
      return await response.json();
    }
    
    if (response.status === 401 && endpoint !== "/auth/login") {
      localStorage.removeItem("auth_token");
    }

    console.error(`POST ${endpoint} failed:`, response.status);
    return null;
  } catch (error) {
    console.error(`POST ${endpoint} error:`, error);
    return null;
  }
}

/**
 * Authenticated POST request with FormData (for file uploads)
 */
export async function postFiles<T = any>(
  endpoint: string,
  formData: FormData
): Promise<T | null> {
  try {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      method: "POST",
      headers: {
        ...getAuthHeaders(),
      },
      body: formData,
      signal: AbortSignal.timeout(1800000),
    });

    if (response.ok) {
      return await response.json();
    }
    
    if (response.status === 401) {
      localStorage.removeItem("auth_token");
    }

    console.error(`POST ${endpoint} failed:`, response.status);
    return null;
  } catch (error) {
    console.error(`POST ${endpoint} error:`, error);
    return null;
  }
}

/**
 * Get the base API URL for constructing static file URLs
 */
export function getApiBase(): string {
  return API_BASE;
}
