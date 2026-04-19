"""
backend/db/user_store.py

MongoDB-backed user management.

Provides register, authenticate, and lookup methods.
Passwords are hashed with bcrypt via passlib — plaintext passwords
are never stored or logged.

Injected into:
    - auth_routes.py (register, login)
    - server.py app.state (shared across all routes)
"""

import uuid
from datetime import datetime, timezone
from typing import Optional, Dict, Any

from pymongo.database import Database
from pymongo.errors import DuplicateKeyError
from passlib.context import CryptContext

_COLLECTION = "users"

# bcrypt hashing via passlib — auto-handles salt generation and verification
_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class UserStore:
    """
    All user operations against MongoDB.

    Constructor receives a pymongo Database object (same pattern as PluginStore).
    """

    def __init__(self, db: Database):
        self.db = db
        self.col = db[_COLLECTION]
        # Unique index on username — enforced at DB level so two concurrent
        # registrations for the same username cannot both succeed.
        self.col.create_index("username", unique=True)
        # Index on user_id for fast lookups
        self.col.create_index("user_id", unique=True)

    # ------------------------------------------------------------------
    # REGISTER
    # ------------------------------------------------------------------

    def register(self, username: str, password: str) -> Dict[str, Any]:
        """
        Create a new user account.

        Args:
            username: Unique username (case-sensitive).
            password: Plaintext password — hashed before storage.

        Returns:
            Dict with user_id, username, created_at.

        Raises:
            ValueError: if the username is already taken.
        """
        now = datetime.now(timezone.utc).isoformat()
        user_id = str(uuid.uuid4())

        doc = {
            "user_id":       user_id,
            "username":      username.strip(),
            "password_hash": _pwd_context.hash(password),
            "created_at":    now,
            "updated_at":    now,
        }

        try:
            self.col.insert_one(doc)
        except DuplicateKeyError:
            raise ValueError(
                f"Username '{username}' is already taken. "
                "Please choose a different username."
            )

        return {
            "user_id":    user_id,
            "username":   username.strip(),
            "created_at": now,
        }

    # ------------------------------------------------------------------
    # AUTHENTICATE
    # ------------------------------------------------------------------

    def authenticate(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Verify credentials and return user info if valid.

        Args:
            username: The username to authenticate.
            password: Plaintext password to verify against stored hash.

        Returns:
            Dict with user_id, username if credentials are valid.
            None if the username does not exist or the password is wrong.
        """
        doc = self.col.find_one({"username": username.strip()})
        if doc is None:
            return None

        if not _pwd_context.verify(password, doc["password_hash"]):
            return None

        return {
            "user_id":  doc["user_id"],
            "username": doc["username"],
        }

    # ------------------------------------------------------------------
    # LOOKUP
    # ------------------------------------------------------------------

    def get_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Return user info by user_id, or None if not found.
        Password hash is never returned.
        """
        doc = self.col.find_one({"user_id": user_id}, {"_id": 0, "password_hash": 0})
        return doc

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """
        Return user info by username, or None if not found.
        Password hash is never returned.
        """
        doc = self.col.find_one(
            {"username": username.strip()},
            {"_id": 0, "password_hash": 0},
        )
        return doc
