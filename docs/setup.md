# Setup Guide

Complete installation and configuration guide for Agentic Stack 2026.

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.11+ | [python.org](https://python.org) |
| pip | 23.0+ | `pip install --upgrade pip` |
| Docker | 24.0+ | [docker.com](https://docker.com) |
| Docker Compose | 2.20+ | Included with Docker Desktop |
| Git | 2.40+ | [git-scm.com](https://git-scm.com) |

**Optional:**
- [uv](https://github.com/astral-sh/uv) — 10-100x faster pip
- [Kubernetes](https://kubernetes.io) 1.28+ — for K8s deployment

---

## 1. Clone the Repository

```bash
git clone https://github.com/your-org/agentic-stack-2026.git
cd agentic-stack-2026
```

---

## 2. Create a Virtual Environment

### Using venv (standard)

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
.venv\Scripts\activate          # Windows
```

### Using uv (recommended, faster)

```bash
pip install uv
uv venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

### Base install (dev tools only)

```bash
pip install -e ".[dev]"
```

### Framework-specific

```bash
# LangGraph
pip install -r frameworks/langgraph/requirements.txt

# CrewAI
pip install -r frameworks/crewai/requirements.txt

# LlamaIndex
pip install -r frameworks/llamaindex/requirements.txt

# All frameworks at once
for f in frameworks/*/requirements.txt; do pip install -r "$f"; done
```

### Capabilities

```bash
pip install -r capabilities/rag/requirements.txt
pip install -r capabilities/memory/requirements.txt
pip install -r capabilities/mcp/requirements.txt
```

---

## 4. Configure Environment Variables

```bash
cp deployment/environments/.env.example .env
```

Open `.env` and fill in your values:

```bash
# Required
OPENAI_API_KEY=sk-...

# Optional — only if using Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Optional — only if using Google
GOOGLE_API_KEY=...

# Database (required for memory features)
DATABASE_URL=postgresql://user:password@localhost:5432/agents

# Redis (required for caching)
REDIS_URL=redis://localhost:6379/0
```

---

## 5. Start Infrastructure Services

### Option A: Docker Compose (recommended)

```bash
cd deployment/docker
docker-compose up -d
```

Services started:
- `postgres` → `localhost:5432`
- `redis` → `localhost:6379`
- `prometheus` → `http://localhost:9090`
- `grafana` → `http://localhost:3000` (admin/admin)

### Option B: Manual

**PostgreSQL:**
```bash
# macOS
brew install postgresql@15 && brew services start postgresql@15

# Ubuntu
sudo apt-get install postgresql-15 && sudo systemctl start postgresql
```

**Redis:**
```bash
# macOS
brew install redis && brew services start redis

# Ubuntu
sudo apt-get install redis-server && sudo systemctl start redis
```

---

## 6. Run Database Migrations

```bash
psql $DATABASE_URL < deployment/migrations/001_initial.sql
```

---

## 7. Verify Installation

```bash
python -c "
from config.settings import Settings
s = Settings()
print('Settings loaded OK')
print(f'Environment: {s.environment}')
"
```

---

## 8. Run Your First Agent

```bash
cd frameworks/langgraph
python starter.py
```

Expected output:
```
🤖 LangGraph Research Agent
Query: What are the key trends in AI agents for 2026?
...
✅ Research complete
```

---

## 9. Launch the Dashboard

```bash
pip install -r ui/requirements.txt
streamlit run ui/dashboard/app.py
```

Open `http://localhost:8501`

---

## 10. Run Tests

```bash
pytest testing/ -v --tb=short
```

---

## Troubleshooting

See [troubleshooting.md](troubleshooting.md) for common issues.

### Quick fixes

**`ModuleNotFoundError: No module named 'langchain'`**
```bash
pip install -r frameworks/langgraph/requirements.txt
```

**`Error: OPENAI_API_KEY not set`**
```bash
export OPENAI_API_KEY=sk-...
# or add to .env file
```

**`Connection refused` to PostgreSQL**
```bash
docker-compose up -d postgres
# or check that PostgreSQL is running
```

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key |
| `ANTHROPIC_API_KEY` | No | — | Anthropic API key |
| `GOOGLE_API_KEY` | No | — | Google AI API key |
| `DATABASE_URL` | For memory | `sqlite:///agents.db` | PostgreSQL connection string |
| `REDIS_URL` | For caching | `redis://localhost:6379/0` | Redis connection string |
| `LOG_LEVEL` | No | `INFO` | Logging level |
| `ENVIRONMENT` | No | `development` | `development`, `staging`, `production` |
| `MAX_CONCURRENT_AGENTS` | No | `10` | Max parallel agent runs |
| `DEFAULT_MODEL` | No | `gpt-4o` | Default LLM model |
| `MAX_TOKENS` | No | `4096` | Default max tokens per call |
