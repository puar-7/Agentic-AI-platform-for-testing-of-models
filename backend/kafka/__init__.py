# backend/kafka/__init__.py
#
# Kafka integration package for the Agentic AI Framework.
#
# Provides:
#   - config.py    — topic names, consumer groups, bootstrap config
#   - events.py    — Pydantic event schemas (producer/consumer contract)
#   - producer.py  — async KafkaProducer singleton (aiokafka)
#   - topics.py    — admin script to create all required topics
#   - health.py    — Kafka connectivity health check
