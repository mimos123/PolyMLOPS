# 🚀 MLOps CIFAR-10 CNN Classifier

End-to-end MLOps pipeline for image classification on **CIFAR-10** using a Convolutional Neural Network (CNN), with fully containerized infrastructure.

## 📋 Tools Used

| Tool | Purpose |
|------|---------|
| **Git** | Source code management |
| **DVC** | Data versioning (remote: MinIO/S3) |
| **MLflow** | Experiment tracking, model registry, artifact storage |
| **ZenML** | Pipeline orchestration |
| **Evidently** | Data drift monitoring + retrain trigger logic |
| **Docker + Docker Compose** | Full containerized environment |
| **TensorFlow/Keras** | CNN model training |
| **MinIO** | S3-compatible object storage (DVC + MLflow artifacts) |

---

## 📁 Project Structure

```
mlops/
├── docker-compose.yml           # Full infrastructure definition
├── requirements.txt             # Python dependencies
├── .gitignore
├── .dvcignore
├── .dvc/
│   ├── config                   # DVC config (local/host)
│   └── config.docker            # DVC config (inside containers)
├── data/
│   └── cifar10.dvc              # DVC tracking file
├── docker/
│   ├── Dockerfile.mlflow        # MLflow tracking server image
│   └── Dockerfile.pipeline      # ML pipeline runner image
├── src/
│   ├── models/
│   │   └── cnn.py               # CNN architecture
│   ├── steps/
│   │   ├── training_steps.py    # All training pipeline steps
│   │   └── monitoring_steps.py  # All monitoring pipeline steps
│   ├── pipelines/
│   │   ├── training_pipeline.py # ZenML training pipeline
│   │   └── monitoring_pipeline.py # ZenML monitoring pipeline
│   └── utils/
│       ├── config.py            # Central configuration
│       └── helpers.py           # Utility functions
├── scripts/
│   ├── run_training.py          # Entry point: training
│   ├── run_monitoring.py        # Entry point: monitoring + auto-retrain
│   └── setup.sh                 # Container setup script
├── monitoring/                  # Generated reports (runtime)
└── model_export/                # Exported models (runtime)
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Docker Compose Network                      │
│                                                                   │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐  │
│  │  MinIO   │   │  MySQL   │   │  MLflow  │   │ ML Pipeline  │  │
│  │ (S3 obj  │   │  (MLflow │   │ Tracking │   │   Runner     │  │
│  │  store)  │   │  backend)│   │  Server  │   │(ZenML+DVC+TF)│  │
│  │ :9000/01 │   │  :3306   │   │  :5000   │   │  interactive │  │
│  └──────────┘   └──────────┘   └──────────┘   └──────────────┘  │
│       ▲              ▲              ▲               │             │
│       │              │              │               ▼             │
│       └──── DVC artifacts ──────── MLflow ──── ZenML Pipelines   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🔄 ZenML Pipelines

### 1. Training Pipeline (`training_pipeline`)

| Step | Description |
|------|-------------|
| `ingest_data` | Download CIFAR-10 via Keras, cache locally, track with DVC |
| `validate_data` | Assert shapes, types, value ranges, no NaN |
| `split_data` | Train/validation split (default 90/10) |
| `preprocess` | Normalize to [0,1], one-hot encode labels |
| `train` | CNN training with data augmentation + MLflow tracking |
| `evaluate` | Test metrics + confusion matrix + classification report |
| `register_model` | Register in MLflow Model Registry |
| `export_model` | Save as TF SavedModel (serving-ready) |

### 2. Monitoring Pipeline (`monitoring_pipeline`)

| Step | Description |
|------|-------------|
| `collect_inference_data` | Load reference data + current inference data |
| `run_evidently_report` | Evidently DataDriftPreset on flattened image features |
| `trigger_decision` | If drift detected → recommend retraining |
| `store_monitoring_artifacts` | Save Evidently report + metrics to MLflow |

---

## 🚀 Quick Start – Exact Commands

### Prerequisites
- **Docker** and **Docker Compose** installed
- **Git** installed
- At least **8 GB RAM** available for Docker

### Step 1: Clone and Start Infrastructure

```bash
# Clone the repository
git clone <repository-url>
cd mlops

# Start all services (MinIO, MySQL, MLflow, ML Pipeline)
docker compose up -d --build
```

Wait for all services to be healthy (~1-2 minutes):

```bash
# Check service status
docker compose ps

# Verify MLflow is up
curl http://localhost:5000/health
```

### Step 2: Access the Pipeline Container

```bash
# Enter the ML pipeline container
docker compose exec ml-pipeline bash
```

### Step 3: Run Setup (inside container)

```bash
# One-time setup: configure DVC, ZenML, verify connectivity
bash scripts/setup.sh
```

### Step 4: Pull Data via DVC

```bash
# Download CIFAR-10 (auto-downloaded on first training run if not cached)
# Or manually trigger DVC pull:
dvc pull
```

### Step 5: Run Training Pipeline

```bash
# Full training (default: 20 epochs)
python scripts/run_training.py

# Quick training for testing (5 epochs)
python scripts/run_training.py --epochs 5 --batch-size 128

# Custom configuration
python scripts/run_training.py --epochs 30 --batch-size 32 --lr 0.0005
```

### Step 6: View Results in MLflow

Open your browser: **http://localhost:5000**

You will see:
- Experiment runs with logged parameters and metrics
- Model artifacts (confusion matrix, classification report)
- Registered model versions in the Model Registry

### Step 7: Run Monitoring (No Drift)

```bash
# Monitor with normal data (should detect no drift)
python scripts/run_monitoring.py
```

### Step 8: Run Monitoring (Simulate Drift)

```bash
# Simulate data drift
python scripts/run_monitoring.py --drift

# Simulate drift + automatically retrain if drift detected
python scripts/run_monitoring.py --drift --auto-retrain --epochs 5
```

### Step 9: Check Monitoring Reports

- **MLflow**: http://localhost:5000 → `cifar10-cnn-monitoring` experiment
- **Evidently HTML reports**: `monitoring/reports/drift_report_*.html`
- **Retrain decisions**: `monitoring/retrain_decisions.json`

### Step 10: MinIO Console (Optional)

Open: **http://localhost:9001** (login: `minioadmin` / `minioadmin`)

Browse:
- `mlflow-artifacts` bucket → MLflow artifacts
- `dvc-storage` bucket → DVC-tracked data

---

## 🛑 Stop Services

```bash
# Stop all services
docker compose down

# Stop and remove volumes (clean reset)
docker compose down -v
```

---

## 🧪 Full Demo Workflow

```bash
# 1. Start infrastructure
docker compose up -d --build

# 2. Enter container
docker compose exec ml-pipeline bash

# 3. Setup
bash scripts/setup.sh

# 4. Train model (quick demo)
python scripts/run_training.py --epochs 5

# 5. Monitor (no drift)
python scripts/run_monitoring.py

# 6. Simulate drift → auto retrain
python scripts/run_monitoring.py --drift --auto-retrain --epochs 3

# 7. Exit container
exit

# 8. Check MLflow UI at http://localhost:5000
# 9. Check MinIO UI at http://localhost:9001
```

---

## ⚙️ Configuration

All configurable parameters are in [`src/utils/config.py`](src/utils/config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEFAULT_EPOCHS` | 20 | Training epochs |
| `DEFAULT_BATCH_SIZE` | 64 | Training batch size |
| `DEFAULT_LEARNING_RATE` | 0.001 | Adam optimizer LR |
| `DRIFT_SHARE_THRESHOLD` | 0.5 | Drift score to trigger retrain |
| `MLFLOW_EXPERIMENT_NAME` | `cifar10-cnn` | MLflow experiment name |
| `MLFLOW_MODEL_NAME` | `cifar10-cnn-model` | MLflow model registry name |

---

## 🧠 CNN Architecture

```
Block 1: Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool → Dropout(0.25)
Block 2: Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool → Dropout(0.25)
Block 3: Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool → Dropout(0.25)
Head:    Flatten → Dense(256) → BN → ReLU → Dropout(0.5) → Dense(10, softmax)
```

Data augmentation: rotation (±15°), width/height shift (10%), horizontal flip.

---

## 📊 Expected Results

| Metric | Value |
|--------|-------|
| Test accuracy | ~88-92% (20 epochs) |
| Test accuracy | ~80-85% (5 epochs, quick demo) |

---

## 👤 Author

- **Email**: salah.gontara@polytecsousse.tn
- **Organization**: École Polytechnique de Sousse
