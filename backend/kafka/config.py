"""
backend/kafka/config.py

Centralised Kafka configuration for the Agentic AI Framework.

All topic names, consumer group IDs, and connection parameters are
defined here.  Every producer and consumer module imports from this
file — never hardcodes topic strings.

Environment variables:
    KAFKA_BOOTSTRAP_SERVERS — comma-separated broker list
        Default: "localhost:9092" (local dev)
        Docker:  "kafka:9092"    (set in docker-compose.yml)
    KAFKA_ENABLED — "true" or "false" (default: "true")
        When "false", producers become no-ops and consumers skip startup.
        Allows the system to run without Kafka during development.
"""

import os

# ------------------------------------------------------------------
# Connection
# ------------------------------------------------------------------

KAFKA_BOOTSTRAP_SERVERS: str = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"
)

KAFKA_ENABLED: bool = os.getenv(
    "KAFKA_ENABLED", "true"
).lower().strip() == "true"

# ------------------------------------------------------------------
# Topic definitions
#
# Naming convention: <domain>.<event>
#   domain = bounded context (doc, query, workflow)
#   event  = past-tense verb describing what happened
# ------------------------------------------------------------------

# Document ingestion pipeline
TOPIC_DOC_UPLOADED: str = "doc.uploaded"
TOPIC_DOC_INDEXED: str = "doc.indexed"
TOPIC_DOC_INDEX_FAILED: str = "doc.index_failed"

# Chat query audit trail
TOPIC_QUERY_AUDIT: str = "query.audit"

# Workflow lifecycle (Phase 3 — future)
TOPIC_WORKFLOW_SUBMITTED: str = "workflow.submitted"
TOPIC_WORKFLOW_COMPLETED: str = "workflow.completed"
TOPIC_WORKFLOW_FAILED: str = "workflow.failed"

# ------------------------------------------------------------------
# Consumer group IDs
#
# Each consumer group tracks its own offset independently.
# Multiple instances of the same consumer share partitions within
# the group (load balancing).
# ------------------------------------------------------------------

GROUP_DOC_INDEXER: str = "doc-indexer-group"
GROUP_QUERY_AUDIT: str = "query-audit-group"

# ------------------------------------------------------------------
# Topic configuration (used by topics.py admin script)
# ------------------------------------------------------------------

TOPIC_CONFIG = {
    TOPIC_DOC_UPLOADED: {
        "num_partitions": 3,
        "replication_factor": 1,
        "retention_ms": 7 * 24 * 60 * 60 * 1000,       # 7 days
    },
    TOPIC_DOC_INDEXED: {
        "num_partitions": 3,
        "replication_factor": 1,
        "retention_ms": 7 * 24 * 60 * 60 * 1000,       # 7 days
    },
    TOPIC_DOC_INDEX_FAILED: {
        "num_partitions": 3,
        "replication_factor": 1,
        "retention_ms": 14 * 24 * 60 * 60 * 1000,      # 14 days
    },
    TOPIC_QUERY_AUDIT: {
        "num_partitions": 3,
        "replication_factor": 1,
        "retention_ms": 30 * 24 * 60 * 60 * 1000,      # 30 days
    },
    TOPIC_WORKFLOW_SUBMITTED: {
        "num_partitions": 2,
        "replication_factor": 1,
        "retention_ms": 7 * 24 * 60 * 60 * 1000,       # 7 days
    },
    TOPIC_WORKFLOW_COMPLETED: {
        "num_partitions": 2,
        "replication_factor": 1,
        "retention_ms": 7 * 24 * 60 * 60 * 1000,       # 7 days
    },
    TOPIC_WORKFLOW_FAILED: {
        "num_partitions": 2,
        "replication_factor": 1,
        "retention_ms": 14 * 24 * 60 * 60 * 1000,      # 14 days
    },
}

# ------------------------------------------------------------------
# Producer defaults
# ------------------------------------------------------------------

PRODUCER_ACKS: str = "all"              # Wait for all ISR replicas
PRODUCER_RETRIES: int = 3               # Retry transient failures
PRODUCER_LINGER_MS: int = 10            # Batch small messages (10ms)
PRODUCER_MAX_REQUEST_SIZE: int = 1048576  # 1 MB max message size
