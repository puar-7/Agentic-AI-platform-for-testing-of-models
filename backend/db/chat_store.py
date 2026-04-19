"""
backend/db/chat_store.py

MongoDB-backed storage for chat sessions and messages.

Provides CRUD for:
    - Chat sessions (user's conversations, each with a model and settings)
    - Chat messages (individual messages within a session)

Collections:
    chat_sessions: {
        session_id, user_id, title, model, persistent_storage,
        created_at, updated_at
    }
    chat_messages: {
        message_id, session_id, user_id, role, content,
        sources (optional), created_at
    }

Injected into:
    - chat_routes.py (save/load messages)
    - chat_session_routes.py (list/delete sessions)
    - server.py app.state
"""

import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

from pymongo.database import Database

_SESSIONS_COLLECTION = "chat_sessions"
_MESSAGES_COLLECTION = "chat_messages"


class ChatStore:
    """
    All chat session and message operations against MongoDB.

    Constructor receives a pymongo Database object.
    """

    def __init__(self, db: Database):
        self.db = db
        self.sessions = db[_SESSIONS_COLLECTION]
        self.messages = db[_MESSAGES_COLLECTION]

        # Indexes for fast lookups
        self.sessions.create_index("session_id", unique=True)
        self.sessions.create_index("user_id")
        self.sessions.create_index([("user_id", 1), ("updated_at", -1)])

        self.messages.create_index("session_id")
        self.messages.create_index([("session_id", 1), ("created_at", 1)])

    # ------------------------------------------------------------------
    # SESSION CRUD
    # ------------------------------------------------------------------

    def create_session(
        self,
        user_id: str,
        model: str = None,
        persistent_storage: bool = False,
        title: str = "New Chat",
    ) -> Dict[str, Any]:
        """
        Create a new chat session.

        Args:
            user_id:            Authenticated user's ID.
            model:              LLM provider name (e.g., "llama", "sarvam").
                                None means use server default.
            persistent_storage: If True, uploaded docs go to shared vector DB.
                                If False (default), docs are session-scoped.
            title:              Session title (auto-updated after first message).

        Returns:
            Dict with session_id, user_id, model, persistent_storage, etc.
        """
        now = datetime.now(timezone.utc).isoformat()
        session_id = str(uuid.uuid4())

        doc = {
            "session_id":         session_id,
            "user_id":            user_id,
            "title":              title,
            "model":              model,
            "persistent_storage": persistent_storage,
            "created_at":         now,
            "updated_at":         now,
        }

        self.sessions.insert_one(doc)
        doc.pop("_id", None)
        return doc

    def get_session(self, session_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a session by ID, only if it belongs to the user.
        Returns None if not found or not owned by user.
        """
        doc = self.sessions.find_one(
            {"session_id": session_id, "user_id": user_id},
            {"_id": 0},
        )
        return doc

    def list_sessions(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        List all sessions for a user, ordered by most recently updated first.
        """
        cursor = (
            self.sessions
            .find({"user_id": user_id}, {"_id": 0})
            .sort("updated_at", -1)
            .limit(limit)
        )
        return list(cursor)

    def update_session(
        self,
        session_id: str,
        user_id: str,
        updates: Dict[str, Any],
    ) -> bool:
        """
        Update session fields. Only supplied fields are changed.
        Returns True if the session was found and updated.
        """
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        result = self.sessions.update_one(
            {"session_id": session_id, "user_id": user_id},
            {"$set": updates},
        )
        return result.modified_count > 0

    def delete_session(self, session_id: str, user_id: str) -> bool:
        """
        Delete a session and all its messages.
        Returns True if the session existed and was deleted.
        """
        result = self.sessions.delete_one(
            {"session_id": session_id, "user_id": user_id},
        )
        if result.deleted_count > 0:
            # Also delete all messages in this session
            self.messages.delete_many({"session_id": session_id})
            return True
        return False

    # ------------------------------------------------------------------
    # MESSAGE CRUD
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Add a message to a session.

        Args:
            session_id: The chat session ID.
            user_id:    The user's ID (for ownership verification).
            role:       "user" or "assistant".
            content:    Message text.
            sources:    Optional list of source documents (for assistant messages).

        Returns:
            The saved message dict.
        """
        now = datetime.now(timezone.utc).isoformat()
        message_id = str(uuid.uuid4())

        doc = {
            "message_id": message_id,
            "session_id": session_id,
            "user_id":    user_id,
            "role":       role,
            "content":    content,
            "sources":    sources or [],
            "created_at": now,
        }

        self.messages.insert_one(doc)

        # Update session timestamp and auto-generate title from first user message
        update_fields = {"updated_at": now}
        if role == "user":
            # Auto-title from first user message (truncated)
            session = self.sessions.find_one({"session_id": session_id})
            if session and session.get("title") == "New Chat":
                auto_title = content[:80].strip()
                if len(content) > 80:
                    auto_title += "..."
                update_fields["title"] = auto_title

        self.sessions.update_one(
            {"session_id": session_id},
            {"$set": update_fields},
        )

        doc.pop("_id", None)
        return doc

    def get_messages(
        self,
        session_id: str,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """
        Get all messages in a session, ordered chronologically.
        """
        cursor = (
            self.messages
            .find({"session_id": session_id}, {"_id": 0})
            .sort("created_at", 1)
            .limit(limit)
        )
        return list(cursor)

    def get_message_count(self, session_id: str) -> int:
        """Return the number of messages in a session."""
        return self.messages.count_documents({"session_id": session_id})
