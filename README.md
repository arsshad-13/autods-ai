# AutoDS AI

An Autonomous Data Scientist platform.

## Architecture

This project consists of two main components:
- **Backend**: FastAPI, SQLAlchemy 2.0 (Async), Alembic, PostgreSQL, scikit-learn, Optuna, joblib
- **Frontend**: Next.js 15, React 19, TypeScript, Tailwind CSS 4, shadcn/ui

## Prerequisites

- Python 3.12+ (or Python 3.10+ locally with matching dependencies)
- Node.js 22 LTS
- PostgreSQL 16+

## Setup & Development

### 1. Database
Ensure PostgreSQL is running and create a database named `autods` (or configure `DATABASE_URL` in `backend/.env`).

### 2. Backend
```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# Unix
source .venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt

# Run migrations
alembic upgrade head

# Start server
uvicorn app.main:app --reload
```

### 3. Frontend
```bash
cd frontend
npm ci
npm run dev
```

### 4. Production Startup (Standalone Build)
`frontend/next.config.ts` sets `output: 'standalone'` for container/Docker deployment, so `npm run start` (`next start`) will warn. To run the production build locally from `frontend/`:

```bash
npm run build
# Copy static assets into the standalone bundle before starting
# Linux/macOS: cp -r .next/static .next/standalone/.next/static && (test -d public && cp -r public .next/standalone/public || true)
# Windows PowerShell: Copy-Item -Recurse -Force .next\static .next\standalone\.next\static
node .next/standalone/server.js
```

## Testing & Quality Checks

### Backend Commands
Run from the `backend/` directory with your virtual environment activated:

```bash
# Run unit tests (no PostgreSQL required)
pytest tests/unit -v

# Run integration tests (requires running PostgreSQL and applied migrations)
pytest tests/integration -v

# Run all backend tests
pytest -v

# Run Ruff linter
ruff check app tests

# Run mypy type checker
mypy app
```

### Frontend Commands
Run from the `frontend/` directory:

```bash
# Run ESLint
npm run lint

# Run TypeScript type validation
npx tsc --noEmit

# Build production bundle
npm run build
```

## Environment Variables
See `.env.example` at the root and `backend/.env.example` for configurable variables.

---

## MLflow Experiment Tracking & Model Registry (Phase 8)

AutoDS AI integrates **MLflow (`3.18.0`)** as an independent service backed by its own dedicated PostgreSQL database (`autods_mlflow`) and local artifact root (`backend/storage/mlflow-artifacts`), preserving the existing FastAPI, PostgreSQL (`autods`), Optuna, and `.joblib` inference flows.

### 1. Create the Dedicated MLflow PostgreSQL Database

Keep MLflow schema migrations strictly isolated from the application database (`autods`):

```powershell
# Using psql on Windows (adjust port/user if needed)
psql -U postgres -h localhost -p 5433 -c "CREATE DATABASE autods_mlflow;"
```

### 2. Configure MLflow in `backend/.env`

```env
MLFLOW_ENABLED=true
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_TRACKING_PORT=5000
MLFLOW_BACKEND_STORE_URI=postgresql+psycopg2://postgres:password@localhost:5433/autods_mlflow
MLFLOW_EXPERIMENT_PREFIX=autods
MLFLOW_ARTIFACT_ROOT=storage/mlflow-artifacts
MLFLOW_REQUEST_TIMEOUT_SECONDS=3.0
```

> If `MLFLOW_ENABLED=false` or the tracking server is stopped, model training, Optuna tuning, and `.joblib` prediction endpoints continue operating without interruption.

### 3. Run the Services Independently (Windows PowerShell)

1. **Terminal 1 — MLflow Tracking Server (`http://127.0.0.1:5000`):**
   ```powershell
   .\backend\scripts\start_mlflow.ps1
   ```
2. **Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`):**
   ```powershell
   cd backend
   .\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
   ```
3. **Terminal 3 — Next.js Frontend (`http://localhost:3000`):**
   ```powershell
   cd frontend
   npm run dev
   ```

### 4. Accessing Dashboards & Registry Workflows

- **MLflow Tracking UI:** Open `http://127.0.0.1:5000` to inspect experiments (`autods-classification`, `autods-regression`, `autods-time-series`), parent Optuna study runs, nested trial runs, parameters, metrics, and serialized `model` artifacts.
- **AutoDS AI Experiments Page:** Open `/experiments` in the web dashboard to filter user-owned experiments, inspect baseline vs. Optuna runs, view child Optuna trials, and inspect parameters, metrics, tags, and artifacts.
- **AutoDS AI Model Registry Page:** Open `/models` to view registered models (`autods_<task>_<algorithm>_<model_uuid>`), compare version metrics, assign or remove `@candidate` and `@champion` aliases, and review the alias promotion audit log.
  - Only explicit user-initiated API/UI actions promote a version to `champion` (`POST /api/v1/registry/models/{model_name}/versions/{version}/aliases/champion`).

### 5. Troubleshooting

- **Backend warns `MLflow tracking server unreachable`:** Confirm `backend/scripts/start_mlflow.ps1` is running and listening on `MLFLOW_TRACKING_PORT` (default `5000`), and verify `MLFLOW_BACKEND_STORE_URI` credentials and port match your PostgreSQL instance.
- **Blank Experiments / Model Registry pages:** Ensure `MLFLOW_ENABLED=true` in `backend/.env`, restart Uvicorn after editing `.env`, and run at least one baseline model training job.

