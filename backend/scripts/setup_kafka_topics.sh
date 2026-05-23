#!/bin/bash
# =============================================================
# scripts/setup_kafka_topics.sh
#
# One-time setup script to create all required Kafka topics.
# Run after docker compose up, when Kafka is healthy.
#
# Usage:
#   chmod +x scripts/setup_kafka_topics.sh
#   ./scripts/setup_kafka_topics.sh
#
# Or run directly inside the backend container:
#   docker exec drdo-backend python -m backend.kafka.topics
# =============================================================

set -e

echo "============================================"
echo "  Kafka Topic Setup"
echo "============================================"

# Check if Kafka container is running
if ! docker ps --format '{{.Names}}' | grep -q drdo-kafka; then
    echo "ERROR: drdo-kafka container is not running."
    echo "Start it with: docker compose up -d kafka"
    exit 1
fi

# Wait for Kafka to be healthy
echo "Waiting for Kafka health check..."
timeout=60
elapsed=0
while ! docker inspect --format='{{.State.Health.Status}}' drdo-kafka 2>/dev/null | grep -q healthy; do
    if [ $elapsed -ge $timeout ]; then
        echo "ERROR: Kafka did not become healthy within ${timeout}s."
        exit 1
    fi
    sleep 2
    elapsed=$((elapsed + 2))
    echo "  ... waiting ($elapsed/${timeout}s)"
done

echo "Kafka is healthy. Creating topics..."

# Run topic creation via the backend container
# (has aiokafka installed and access to backend.kafka.topics)
docker exec drdo-backend python -m backend.kafka.topics

echo ""
echo "============================================"
echo "  Topic setup complete!"
echo "  View topics at: http://localhost:8082"
echo "============================================"
