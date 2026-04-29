# Agentic AI Project Documentation (Backend-Focused)

This document is intentionally backend-first and presentation-ready.  
Frontend details are kept minimal because that side is still under active parallel development.


## 1) Architecture Flow (Documentation Version)

![System Architecture Flowchart](architecture.png)


## 2) Services and Port Mapping

From `docker-compose.yml`:

- `frontend` (Streamlit): `8501`
- `backend` (FastAPI main service): `8000`
- `blackbox` (FastAPI + MCP): `8001`
- `mongo` (MongoDB): `27017`
- `redis` (broker/result backend): `6379`
- `celery-worker`: background worker (no public HTTP port)
- `flower` (Celery dashboard): `5555`

## 3) MongoDB Collections and Schemas

Database: `agentic_framework` (default from env `MONGODB_DB`)

### 3.1 `users`

Purpose: user authentication and identity.

Core fields:
- `user_id: string (UUID)`
- `username: string` (unique index)
- `password_hash: string` (bcrypt hash via passlib)
- `created_at: ISO datetime`
- `updated_at: ISO datetime`

Indexes:
- unique `username`
- unique `user_id`

---

### 3.2 `chat_sessions`

Purpose: chat session metadata per user.

Core fields:
- `session_id: string (UUID)`
- `user_id: string (UUID)`
- `title: string`
- `model: string | null` (`llama` / `sarvam` / `ollama` or null for default)
- `persistent_storage: bool`
- `created_at: ISO datetime`
- `updated_at: ISO datetime`

Indexes:
- unique `session_id`
- `user_id`
- compound `(user_id, updated_at desc)`

---

### 3.3 `chat_messages`

Purpose: message-level chat history.

Core fields:
- `message_id: string (UUID)`
- `session_id: string (UUID)`
- `user_id: string (UUID)`
- `role: "user" | "assistant"`
- `content: string`
- `sources: array` (optional retrieved context objects)
- `created_at: ISO datetime`

Indexes:
- `session_id`
- compound `(session_id, created_at asc)`

---

### 3.4 `plugins`

Purpose: dynamic plugin registry (MCP-backed workflow plugins).

Core fields:
- `name: string` (slug; unique, used as `execution_mode`)
- `display_name: string`
- `description: string`
- `mcp_url: string` (SSE endpoint)
- `input_requirements: object`:
  - `dataset_name`, `model_name`, `similarity`, `explainer`, `target_variable`, `spurious_attribute` (bool flags)
- `execution_type: "sync" | "async"`
- `poll_interval_seconds: int`
- `poll_timeout_seconds: int`
- `enabled: bool`
- `version: string`
- `created_at: ISO datetime`
- `updated_at: ISO datetime`

Index:
- unique `name`

---

### 3.5 `document_metadata`

Purpose: global persistent document dedup/index registry.

Core fields:
- `filename: string`
- `hash: string` (SHA-256; content-based dedupe)
- `indexed_at: ISO datetime`

Indexes:
- unique sparse `hash`
- `filename`

---

### 3.6 `workflow_executions`

Purpose: workflow run history per user.

Stored snapshot structure (high level):
- `run_id: string (UUID)`  
- `user_id: string (UUID | null)`
- `metadata`:
  - `execution_timestamp: ISO datetime`
  - `user_id` (duplicated for convenience)
- `input`:
  - `raw_text: string`
  - `parsed: object`
- `nodes`:
  - `router`
  - `white_box`
  - `black_box`
  - `report`
  - `evaluation`
- `status`:
  - `state: "success" | "failed"`
  - `error: string | null`

## 4) API Reference

Base URLs:
- Main backend: `http://<host>:8000`
- Blackbox service: `http://<host>:8001`

Auth header for protected routes:
- `Authorization: Bearer <JWT_TOKEN>`

### 4.1 Auth APIs (`/auth`)

- `POST /auth/register`
  - Body: `{ "username": "...", "password": "..." }`
  - Returns: `{ "user_id", "username", "token" }`

- `POST /auth/login`
  - Body: `{ "username": "...", "password": "..." }`
  - Returns: `{ "user_id", "username", "token" }`

- `POST /auth/logout`
  - Stateless logout confirmation message.

- `GET /auth/me` (protected)
  - Returns current token user info.

---

### 4.2 Model API

- `GET /models`
  - Returns list of configured providers with availability flags.

---

### 4.3 Chat APIs (`/chat`)

- `POST /chat/` (protected)
  - Body:
    - `query: string`
    - `session_id?: string`
    - `model?: string`
    - `persistent_storage?: bool`
    - `history?: [{role, content}]`
  - Returns:
    - `answer: string`
    - `sources: []`
    - `session_id: string`

- `GET /chat/sessions` (protected)
  - Query: `limit` (default 50)
  - Returns: list of user sessions.

- `GET /chat/sessions/{session_id}` (protected)
  - Returns: session metadata + message list.

- `PUT /chat/sessions/{session_id}` (protected)
  - Body: `{ "title"?: "...", "model"?: "..." }`
  - Returns update confirmation.

- `DELETE /chat/sessions/{session_id}` (protected)
  - Deletes session + messages (and ephemeral store if applicable).

---

### 4.4 Document APIs

- `GET /documents` (protected)
  - Query optional: `session_id`
  - No `session_id`: global persistent filenames.
  - With `session_id`: session-scoped ephemeral filenames.

- `POST /upload-docs` (protected, multipart/form-data)
  - Fields:
    - `files[]` (supports direct files and one `.zip`)
    - `session_id?`
    - `persistent_storage` (`"true"`/`"false"`)
  - Returns:
    - `source`, `indexed`, `skipped_duplicates`, `skipped_unsupported`, `failed`, `total_indexed`, `session_id`

- `POST /clear` (protected)
  - Body optional: `{ "session_id"?: "..." }`
  - With `session_id`: clear that session's ephemeral docs.
  - Without: clear shared uploads, index snapshot, and metadata.

---

### 4.5 Workflow APIs (`/workflow`)

- `POST /workflow/` (protected)
  - Body: `{ "config_text": "<structured workflow config>" }`
  - Runs unified workflow graph (white/black/both/plugin route).
  - On success may include:
    - `report_available: true`
    - `report_id: <uuid>`

- `GET /workflow/history` (protected)
  - Query: `limit` (default 50)
  - Returns summarized run history for current user.

- `GET /workflow/history/{run_id}` (protected)
  - Returns full stored execution snapshot for that run.

---

### 4.6 Report API

- `GET /report/{report_id}` (protected)
  - Downloads generated `.docx` report.

---

### 4.7 Plugin APIs

- `GET /plugins`
  - Query: `enabled_only` (bool)
  - Returns registry list.

- `POST /plugins`
  - Registers plugin definition.

- `GET /plugins/{name}`
  - Fetch single plugin by slug.

- `PUT /plugins/{name}`
  - Partial update plugin fields.

- `DELETE /plugins/{name}`
  - Remove plugin definition.

- `POST /plugins/{name}/validate`
  - Probes plugin MCP SSE endpoint and checks required tools.

---

### 4.8 Misc API

- `GET /health`
  - Backend health and store availability.

## 5) Blackbox Service APIs (`:8001`)

- `POST /build`
  - Body:
    - `dataset_name` (default `CELEBA`)
    - `model_name` (default `RESNET`)
    - `similarity` (default `COSINE`)
    - `explainer` (default `LIME`)
  - Returns:
    - `status: "processing"`
    - `job_id`
    - `message`

- `GET /status/{job_id}`
  - Returns:
    - `status: processing | completed | failed | not_found`
    - plus progress/result/error payload based on state

- `POST /infer`
  - Body:
    - `query_image_path: string`
    - `job_id: string` (completed build job)
    - optional `dataset_name`, `model_name`, `similarity`
  - Returns retrieval inference results from selected job workspace.

- MCP mounted at `/mcp`
  - SSE endpoint: `GET /mcp/sse`
  - Message endpoint: `POST /mcp/messages/`

## 6) Key Features (Backend)

- Multi-user JWT auth with route protection and user-scoped data access.
- Dual-mode execution:
  - **Chat mode**: retrieval + LLM response with session memory.
  - **Workflow mode**: structured parser + routed execution + report/evaluation.
- Dynamic plugin architecture:
  - runtime plugin registry in MongoDB
  - MCP-based invocation
  - sync/async plugin support with polling.
- Document processing supports both:
  - global persistent vector store
  - session-scoped ephemeral store.
- Black-box compute offloaded to Celery with per-job isolated workspace.
- Workflow history persistence and downloadable `.docx` reports.



