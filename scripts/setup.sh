#!/bin/bash
# ──────────────────────────────────────────────────
# setup.sh – Initialize environment inside the container
# Run this once after: docker compose exec ml-pipeline bash
# ──────────────────────────────────────────────────
set -e

echo "🔧 Setting up MLOps environment ..."

# ── Configure DVC for Docker (MinIO via service name) ──
echo "Configuring DVC remote for Docker ..."
if [ -f /app/.dvc/config.docker ]; then
    cp /app/.dvc/config.docker /app/.dvc/config
    echo "  ✅ DVC config updated for Docker network"
fi

# ── Initialize ZenML ──
echo "Initializing ZenML ..."
cd /app
zenml init 2>/dev/null || true
echo "  ✅ ZenML initialized"

# ── Verify MLflow connectivity ──
echo "Checking MLflow server ..."
for i in $(seq 1 10); do
    if curl -sf http://mlflow:5000/health > /dev/null 2>&1; then
        echo "  ✅ MLflow server is reachable"
        break
    fi
    echo "  Waiting for MLflow ... ($i/10)"
    sleep 3
done

# ── Verify MinIO connectivity ──
echo "Checking MinIO ..."
for i in $(seq 1 10); do
    if curl -sf http://minio:9000/minio/health/live > /dev/null 2>&1; then
        echo "  ✅ MinIO is reachable"
        break
    fi
    echo "  Waiting for MinIO ... ($i/10)"
    sleep 3
done

echo ""
echo "════════════════════════════════════════════"
echo "  Setup complete! Available commands:"
echo ""
echo "  Train:    python scripts/run_training.py --epochs 5"
echo "  Monitor:  python scripts/run_monitoring.py"
echo "  Drift:    python scripts/run_monitoring.py --drift --auto-retrain"
echo "════════════════════════════════════════════"
