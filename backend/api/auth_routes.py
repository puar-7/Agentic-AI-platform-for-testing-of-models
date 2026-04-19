"""
backend/api/auth_routes.py

Authentication endpoints for user registration, login, logout, and
current user info.

All endpoints are public (no auth required) except GET /auth/me.

Endpoints:
    POST /auth/register  — create a new user account
    POST /auth/login     — authenticate and receive JWT token
    POST /auth/logout    — client-side token discard (stateless)
    GET  /auth/me        — return current user info from JWT
"""

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel, Field

from backend.api.auth_middleware import create_access_token, get_current_user

router = APIRouter()


# ------------------------------------------------------------------
# Request / Response schemas
# ------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="Unique username. 3-50 characters.",
    )
    password: str = Field(
        ...,
        min_length=6,
        max_length=128,
        description="Password. Minimum 6 characters.",
    )


class LoginRequest(BaseModel):
    username: str = Field(..., description="Username")
    password: str = Field(..., description="Password")


class AuthResponse(BaseModel):
    user_id: str
    username: str
    token: str


class UserInfo(BaseModel):
    user_id: str
    username: str


# ------------------------------------------------------------------
# Helper to get UserStore from app.state
# ------------------------------------------------------------------

def _get_user_store(request: Request):
    store = getattr(request.app.state, "user_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "User store is not available. "
                "MongoDB may not be connected — check server logs."
            ),
        )
    return store


# ------------------------------------------------------------------
# REGISTER
# ------------------------------------------------------------------

@router.post("/register", response_model=AuthResponse, status_code=201)
def register(data: RegisterRequest, request: Request):
    """
    Create a new user account and return a JWT token.

    The user is automatically logged in after registration —
    the frontend does not need to call /login separately.
    """
    store = _get_user_store(request)

    # Validate username format (alphanumeric + underscores)
    clean_username = data.username.strip()
    if not clean_username:
        raise HTTPException(
            status_code=400,
            detail="Username cannot be empty.",
        )

    try:
        user = store.register(clean_username, data.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    token = create_access_token(user["user_id"], user["username"])

    return AuthResponse(
        user_id=user["user_id"],
        username=user["username"],
        token=token,
    )


# ------------------------------------------------------------------
# LOGIN
# ------------------------------------------------------------------

@router.post("/login", response_model=AuthResponse)
def login(data: LoginRequest, request: Request):
    """
    Authenticate with username and password, receive a JWT token.

    The token must be included in all subsequent requests as:
        Authorization: Bearer <token>
    """
    store = _get_user_store(request)

    user = store.authenticate(data.username, data.password)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
        )

    token = create_access_token(user["user_id"], user["username"])

    return AuthResponse(
        user_id=user["user_id"],
        username=user["username"],
        token=token,
    )


# ------------------------------------------------------------------
# LOGOUT
# ------------------------------------------------------------------

@router.post("/logout")
def logout():
    """
    Logout endpoint.

    JWT is stateless — the server does not store sessions.
    The frontend discards the token on its end.
    This endpoint exists for API completeness and to give the
    frontend a clear endpoint to call on logout.
    """
    return {"message": "Logged out. Please discard the token on the client."}


# ------------------------------------------------------------------
# ME (protected — requires valid JWT)
# ------------------------------------------------------------------

@router.get("/me", response_model=UserInfo)
def get_me(user: dict = Depends(get_current_user)):
    """
    Return the currently authenticated user's info.
    Extracts user_id and username from the JWT token.
    """
    return UserInfo(
        user_id=user["user_id"],
        username=user["username"],
    )
