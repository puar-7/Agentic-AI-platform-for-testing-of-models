# Kafka Integration — Agentic AI Framework

## Overview

Apache Kafka is integrated as an event-driven middleware layer for
asynchronous document ingestion, query audit trails, and workflow
lifecycle notifications. Kafka complements (does not replace) the
existing Redis/Celery infrastructure.

| Component | Role |
|-----------|------|
| **Kafka** | Event streaming — durable, replayable event log |
| **Redis** | Celery broker + result backend (ML pipeline) |
| **Celery** | Long-running ML task execution (unchanged) |

## Architecture

```
                    ┌─────────────┐
                    │  Streamlit  │
                    │  Frontend   │
                    └──────┬──────┘
                           │ HTTP
                    ┌──────▼──────┐
                    │   FastAPI   │
                    │  Backend    │──── Kafka Producer
                    │  (8000)     │        │
                    └──────┬──────┘        │
                           │               │
              ┌────────────┼───────────────┼──────────┐
              │            │               │          │
        ┌─────▼────┐  ┌───▼────┐  ┌───────▼───────┐  │
        │ MongoDB  │  │ Redis  │  │    Kafka      │  │
        │          │  │        │  │  (KRaft mode) │  │
        └──────────┘  └───┬────┘  └───────┬───────┘  │
                          │               │          │
                    ┌─────▼────┐  ┌───────▼───────┐  │
                    │  Celery  │  │  Doc Indexer   │  │
                    │  Worker  │  │  Consumer      │  │
                    └──────────┘  └───────────────┘  │
                                                     │
                                              ┌──────▼──────┐
                                              │  Kafka UI   │
                                              │  (8082)     │
                                              └─────────────┘
```

## Topics

| Topic | Partitions | Retention | Purpose |
|-------|-----------|-----------|---------|
| `doc.uploaded` | 3 | 7 days | File saved, needs indexing |
| `doc.indexed` | 3 | 7 days | Indexing succeeded |
| `doc.index_failed` | 3 | 14 days | Indexing failed (DLQ) |
| `query.audit` | 3 | 30 days | Chat query audit trail |
| `workflow.submitted` | 2 | 7 days | Workflow run started |
| `workflow.completed` | 2 | 7 days | Workflow run succeeded |
| `workflow.failed` | 2 | 14 days | Workflow run failed |

## Setup

### 1. Start Kafka

```bash
docker compose up -d kafka kafka-ui
```

Wait for health check to pass (~30s):
```bash
docker compose ps kafka   # Should show "healthy"
```

### 2. Rebuild Backend Image

```bash
docker compose build backend
```

(Needed because `requirements_main.txt` now includes `aiokafka`.)

### 3. Create Topics

```bash
# Option A: via shell script
chmod +x scripts/setup_kafka_topics.sh
./scripts/setup_kafka_topics.sh

# Option B: directly via the backend container
docker exec drdo-backend python -m backend.kafka.topics
```

### 4. Verify Integration

```bash
docker exec drdo-backend python -m backend.kafka.verify
```

### 5. Start All Services

```bash
docker compose up -d
```

### Kafka UI

Browse topics, messages, and consumer groups at:
**http://localhost:8082**

## File Structure

```
backend/kafka/
├── __init__.py          # Package docstring
├── __main__.py          # python -m backend.kafka.topics entry point
├── config.py            # Topic names, groups, bootstrap config
├── events.py            # Pydantic event schemas (producer/consumer contract)
├── producer.py          # Async KafkaProducer singleton (aiokafka)
├── topics.py            # Admin script — creates all topics
├── health.py            # Connectivity health check
├── verify.py            # End-to-end integration verification
└── consumers/
    └── __init__.py      # Consumer package (Phase 1: doc_indexer, Phase 2: query_audit)
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Comma-separated broker list |
| `KAFKA_ENABLED` | `true` | Set to `false` to disable Kafka entirely |

## Design Decisions

1. **KRaft mode (no Zookeeper):** Kafka 3.7+ supports KRaft for metadata
   management, eliminating the need for a separate Zookeeper container.
   Simpler deployment for a single-node dev/research cluster.

2. **aiokafka (not confluent-kafka):** Pure Python, no C library dependency
   (`librdkafka`), no Dockerfile changes needed. Native async/await support
   for FastAPI's event loop.

3. **Kafka complements Celery:** The ML pipeline (30+ minute runs) stays on
   Celery/Redis. Kafka handles event streaming (sub-second). Different tools
   for different problems.

4. **KAFKA_ENABLED flag:** Graceful degradation — the system works without
   Kafka. The producer becomes a no-op, and all event publishing silently
   skips. Useful for local development without Docker.

5. **Explicit topic creation:** `auto.create.topics.enable=false` in Kafka
   config. Topics are created via the admin script with explicit partition
   counts and retention policies. Prevents accidental topic creation from
   typos in topic names.
