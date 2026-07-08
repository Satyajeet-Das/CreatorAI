# Celery Setup Guide for Windows

## Quick Start

### 1. Ensure Dependencies Are Installed
```bash
cd c:\VS Code\CreatorAI\apps\backend
pip install celery groq redis
```

### 2. Start Infrastructure (Redis, Postgres, etc.)
```bash
cd c:\VS Code\CreatorAI
docker compose -f infra/docker-compose.base.yml up -d
```

### 3. Start Celery Worker
```bash
cd c:\VS Code\CreatorAI\apps\backend

# Option A: Using the PowerShell script
.\start_celery.ps1

# Option B: Direct command
celery -A app.workers.celery_app worker -Q ingestion -P solo -l info --without-gossip --without-mingle --without-heartbeat
```

### 4. Start Uvicorn (in a new terminal)
```bash
cd c:\VS Code\CreatorAI\apps\backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Troubleshooting

### Issue: "No such file or directory" on PowerShell script
**Solution**: You may need to allow script execution:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\start_celery.ps1
```

### Issue: "Error: No module named 'celery'"
**Solution**: Install Celery:
```bash
pip install celery
```

### Issue: "Connection refused" (Redis)
**Solution**: Ensure Redis container is running:
```bash
docker ps | findstr redis
```

If not running:
```bash
cd c:\VS Code\CreatorAI
docker compose -f infra/docker-compose.base.yml up redis
```

### Issue: "Worker online" but no tasks received
**Solution**: 
1. Run diagnostics:
   ```bash
   python test_celery.py
   ```

2. Check that the API is sending tasks correctly. Verify in the uvicorn logs when you POST to `/ingest`

3. Ensure the task queue name matches (`ingestion` in both config and API)

### Issue: Tasks showing in worker but not executing
**Solution**: This usually means the task function itself is failing. Check:
1. Worker logs for error messages
2. Task dependencies (YouTube API, Whisper model, etc.)
3. Environment variables (.env file is set up)

## Monitoring Tasks

### Check Active Workers
```bash
# In a Python REPL or script
from app.workers.celery_app import celery_app
inspect = celery_app.control.inspect()
print(inspect.active())  # Currently running tasks
print(inspect.stats())   # Worker statistics
```

### View Task Results
```bash
# Tasks are stored in Redis with key: celery-task-meta-{task_id}
# You can inspect via redis-cli or in your logs
```

## Windows-Specific Settings

The worker is configured with these Windows-compatible settings:

```python
-P solo              # Single process pool (required for Windows)
--without-gossip     # Disable cluster gossip (Windows issues)
--without-mingle     # Skip worker greeting (Windows compatibility)
--without-heartbeat  # Disable heartbeat (reduces Windows issues)
```

These are already in `celery_app.py` config, so they apply automatically.

## Architecture

**Task Flow:**
1. POST `/ingest` → Creates `ingest_video` task → Adds to Redis queue
2. Celery worker polls queue → Picks up task → Runs `ingest_video` function
3. Task publishes progress via Redis pubsub → WebSocket → Frontend

**Queue Structure:**
- Broker: Redis at `redis://localhost:6379/0`
- Backend: Same Redis instance (for task results)
- Queue: `ingestion` (dedicated for ingestion tasks)

## Quick Commands Reference

```bash
# Start worker
celery -A app.workers.celery_app worker -Q ingestion -P solo -l info

# Test Celery connection
python test_celery.py

# View registered tasks
python -c "from app.workers.celery_app import celery_app; print(celery_app.tasks.keys())"

# Purge all queued tasks (careful!)
python -c "from app.workers.celery_app import celery_app; celery_app.control.purge()"

# Check queue length via Redis CLI
redis-cli LLEN celery
redis-cli LLEN celery.ingestion
```
