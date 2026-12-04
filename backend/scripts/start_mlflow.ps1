<#
.SYNOPSIS
    Starts the standalone AutoDS AI MLflow Tracking Server.

.DESCRIPTION
    Runs MLflow Tracking Server as an independent process backed by the dedicated
    PostgreSQL database (autods_mlflow) and persistent local artifact directory.
    Never embeds MLflow inside FastAPI.
#>

param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Split-Path -Parent $ScriptDir
$EnvFile = Join-Path $BackendDir ".env"

if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line -split "=", 2
            $key = $parts[0].Trim()
            $val = $parts[1].Trim().Trim('"').Trim("'")
            if (-not [Environment]::GetEnvironmentVariable($key, "Process")) {
                [Environment]::SetEnvironmentVariable($key, $val, "Process")
            }
        }
    }
}

if ($Port -eq 0) {
    $envPort = $env:MLFLOW_TRACKING_PORT
    $Port = if ($envPort) { [int]$envPort } else { 5000 }
}

$BackendStoreUri = $env:MLFLOW_BACKEND_STORE_URI
if (-not $BackendStoreUri) {
    throw "MLFLOW_BACKEND_STORE_URI must be set in backend/.env or environment variables (e.g. postgresql+psycopg2://postgres:<password>@localhost:5433/autods_mlflow)."
}

$ArtifactRoot = $env:MLFLOW_ARTIFACT_ROOT
if (-not $ArtifactRoot) {
    $ArtifactRoot = Join-Path $BackendDir "storage\mlflow-artifacts"
} elseif (-not [System.IO.Path]::IsPathRooted($ArtifactRoot)) {
    $ArtifactRoot = Join-Path $BackendDir $ArtifactRoot
}

New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null
$ArtifactUri = ([System.Uri]$ArtifactRoot).AbsoluteUri

$MlflowExe = Join-Path $BackendDir ".venv\Scripts\mlflow.exe"
if (-not (Test-Path $MlflowExe)) {
    throw "MLflow executable not found at $MlflowExe. Activate/install backend/.venv first."
}

Write-Host "Starting AutoDS AI MLflow Tracking Server..." -ForegroundColor Cyan
Write-Host "  Host / Port   : http://${BindHost}:${Port}"
Write-Host "  Artifact Root : $ArtifactUri"

& $MlflowExe server `
    --backend-store-uri $BackendStoreUri `
    --default-artifact-root $ArtifactUri `
    --host $BindHost `
    --port $Port
