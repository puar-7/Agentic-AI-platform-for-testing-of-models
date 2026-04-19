"""
backend/api/auth_middleware.py

JWT token creation, validation, and FastAPI dependency for route protection.

Uses python-jose for JWT encoding/decoding and provides a reusable
`get_current_user` dependency that extracts the authenticated user
from the Authorization header on every protected request.

JWT payload schema:
    {
        "sub": "<user_id>",
        "username": "<username>",
        "exp": <unix timestamp>
    }

Token is returned in the login response and must be sent by the
React frontend as:
    Authorization: Bearer <token>
"""

import os
from datetime import datetime, timezone, timedelta
from typing import Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt

# ------------------------------------------------------------------
# Configuration — from environment with sensible defaults
# ------------------------------------------------------------------

# IMPORTANT: Override JWT_SECRET_KEY in production via .env
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "agentic-framework-dev-secret-change-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = int(os.getenv("JWT_EXPIRY_HOURS", "24"))

# FastAPI security scheme — extracts Bearer token from Authorization header
_security = HTTPBearer()


# ------------------------------------------------------------------
# Token creation
# ------------------------------------------------------------------

def create_access_token(user_id: str, username: str) -> str:
    """
    Create a JWT access token for an authenticated user.

    Args:
        user_id:  UUID string from the users collection.
        username: Username string (included for convenience in frontend).

    Returns:
        Encoded JWT string.
    """
    expire = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRY_HOURS)
    payload = {
        "sub":      user_id,
        "username": username,
        "exp":      expire,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


# ------------------------------------------------------------------
# Token validation
# ------------------------------------------------------------------

def decode_access_token(token: str) -> Dict[str, str]:
    """
    Decode and validate a JWT access token.

    Returns:
        Dict with user_id and username.

    Raises:
        HTTPException 401 if the token is expired, malformed, or missing fields.
    """
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {e}",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    username = payload.get("username")

    if not user_id or not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload is missing required fields.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {"user_id": user_id, "username": username}


# ------------------------------------------------------------------
# FastAPI dependency — use on any route that needs authentication
#
# Usage:
#     @router.get("/protected")
#     def my_route(user: dict = Depends(get_current_user)):
#         user_id = user["user_id"]
# ------------------------------------------------------------------

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
) -> Dict[str, str]:
    """
    FastAPI dependency that extracts and validates the JWT from the
    Authorization: Bearer <token> header.

    Returns:
        Dict with user_id and username.

    Raises:
        HTTPException 401 if no token, invalid token, or expired.
        HTTPException 403 if the auth scheme is not Bearer.
    """
    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid authentication scheme. Use Bearer token.",
        )

    return decode_access_token(credentials.credentials)
