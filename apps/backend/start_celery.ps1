#!/bin/bash
# start_celery.ps1 - Windows PowerShell script to start Celery worker

# Ensure you're in the backend directory
Set-Location "$PSScriptRoot"

# Activate venv if not already
if (-not (Test-Path ".venv/Scripts/Activate.ps1")) {
    Write-Error "Virtual environment not found. Run: python -m venv .venv"
    exit 1
}

# Start Celery worker with Windows-compatible settings
Write-Host "Starting Celery worker for Windows..." -ForegroundColor Green
Write-Host "Worker will process 'ingestion' queue tasks" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop" -ForegroundColor Yellow
Write-Host ""

# Windows-compatible Celery command
# -P solo: Single process pool (required for Windows)
# -Q ingestion: Listen only on 'ingestion' queue
# -l info: Log level
# -A app.workers.celery_app: Celery app module
celery -A app.workers.celery_app worker `
    -Q ingestion `
    -P solo `
    -l info `
    --without-gossip `
    --without-mingle `
    --without-heartbeat
