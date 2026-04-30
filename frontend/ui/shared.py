import os
import requests
import streamlit as st

# Backend base URL.
# Local dev default: http://127.0.0.1:8000
# Docker deployment: set BACKEND_URL=http://backend:8000 in .env
API_BASE = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")

# Fixed demo credentials — guide skips login entirely.
# The first call auto-registers if the account doesn't exist yet,
# then auto-logs in on every subsequent browser session.
_DEMO_USERNAME = "demo"
_DEMO_PASSWORD = "drdo2024"


# ------------------------------------------------------------------
# Token management
# ------------------------------------------------------------------

def get_token() -> str:
    """
    Returns a valid JWT, transparently logging in or registering.

    Flow:
        1. Return cached token from session_state if present.
        2. Try POST /auth/login with demo credentials.
        3. If login fails (first run), try POST /auth/register.
        4. Cache the token in session_state for this browser session.

    Returns "" if the backend is unreachable — callers degrade gracefully.
    """
    if st.session_state.get("auth_token"):
        return st.session_state["auth_token"]

    # Step 1 — try login (normal case after first run)
    try:
        resp = requests.post(
            f"{API_BASE}/auth/login",
            json={"username": _DEMO_USERNAME, "password": _DEMO_PASSWORD},
            timeout=10,
        )
        if resp.status_code == 200:
            st.session_state["auth_token"] = resp.json()["token"]
            return st.session_state["auth_token"]
    except Exception:
        pass

    # Step 2 — first run: register account then return token
    try:
        resp = requests.post(
            f"{API_BASE}/auth/register",
            json={"username": _DEMO_USERNAME, "password": _DEMO_PASSWORD},
            timeout=10,
        )
        if resp.status_code in (200, 201):
            st.session_state["auth_token"] = resp.json()["token"]
            return st.session_state["auth_token"]
    except Exception:
        pass

    return ""


def _auth_headers() -> dict:
    """Return Authorization header dict, or empty dict if token unavailable."""
    token = get_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


# ------------------------------------------------------------------
# HTTP helpers — all requests carry the auth header automatically
# ------------------------------------------------------------------

def get_json(endpoint: str, params: dict = None):
    """
    Authenticated GET request.

    Args:
        endpoint: Path relative to API_BASE (e.g. "/documents").
        params:   Optional query parameters dict.

    Returns:
        requests.Response
    """
    return requests.get(
        f"{API_BASE}{endpoint}",
        params=params,
        headers=_auth_headers(),
        timeout=30,
    )


def post_json(endpoint: str, payload: dict):
    """
    Authenticated JSON POST request.

    Args:
        endpoint: Path relative to API_BASE.
        payload:  Dict serialised as JSON body.

    Returns:
        requests.Response
    """
    return requests.post(
        f"{API_BASE}{endpoint}",
        json=payload,
        headers=_auth_headers(),
        timeout=1800,
    )


def post_files(endpoint: str, files, data: dict = None):
    """
    Authenticated multipart/form-data POST request.

    Args:
        endpoint: Path relative to API_BASE.
        files:    List of (field, (filename, bytes, content_type)) tuples.
        data:     Optional dict of additional form fields (e.g. session_id,
                  persistent_storage). Sent as form fields alongside the files.

    Returns:
        requests.Response
    """
    return requests.post(
        f"{API_BASE}{endpoint}",
        files=files,
        data=data or {},
        headers=_auth_headers(),
        timeout=1800,
    )