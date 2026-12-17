import os

# Keep existing Postgres outbox unit/integration tests deterministic even when
# .env sets EVENT_BUS_BACKEND=kafka for the Docker Compose stack.
os.environ.setdefault("EVENT_BUS_BACKEND", "postgres")
