# backend/kafka/consumers/__init__.py
#
# Kafka consumer workers for the Agentic AI Framework.
#
# Each consumer runs as an async task within the consumer runner
# process (startup.py).  Consumers are:
#   - doc_indexer.py     — processes doc.uploaded events (Phase 1)
#   - query_audit.py     — persists query.audit events (Phase 2)
