# RAG Service API

A self-hosted **Retrieval-Augmented Generation (RAG)** API service. Upload knowledge files (PDF, DOCX, TXT, CSV), create named RAG entities, and query them with natural language prompts to get answers grounded in your documents.

Built with **FastAPI**, **ChromaDB**, **sentence-transformers**, and **LiteLLM** (DeepSeek by default — hot-swappable to any LLM).

---

## Requirements

- Python 3.11+
- pip

## Setup

```bash
# Clone the repo
git clone <your-repo-url> && cd rag-service

# Create virtual environment
python -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and set LLM_API_KEY to your DeepSeek API key
```

## Run

**Development:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Production:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4 --log-level info
```

---

## API Reference

| Method   | Path                                | Description                     | Body / Params                        |
|----------|-------------------------------------|---------------------------------|--------------------------------------|
| `GET`    | `/health`                           | Health check                    | —                                    |
| `POST`   | `/v0/rag`                           | Create a RAG with files         | `multipart/form-data`: name, description, system_prompt?, files |
| `GET`    | `/v0/rag/user`                      | List all RAGs                   | —                                    |
| `GET`    | `/v0/rag/{rag_id}`                  | Get RAG by ID (with files)      | —                                    |
| `PUT`    | `/v0/rag/{rag_id}`                  | Update RAG meta / add files     | `multipart/form-data`: name?, description?, system_prompt?, files? |
| `DELETE` | `/v0/rag/{rag_id}`                  | Delete a RAG                    | —                                    |
| `GET`    | `/v0/rag/{rag_id}/system-prompt`    | View system prompt              | —                                    |
| `PATCH`  | `/v0/rag/{rag_id}/system-prompt`    | Update system prompt            | `json`: `{ "system_prompt": "..." }` |
| `POST`   | `/v0/rag/{rag_id}/prompt`           | Query a RAG                     | `json`: `{ "prompt": "...", "model?": "...", "system_prompt?": "..." }` |

### Create RAG — `POST /v0/rag`
```bash
curl -X POST http://localhost:8000/v0/rag \
  -F "name=My Knowledge Base" \
  -F "description=Company policies" \
  -F "system_prompt=You are a helpful assistant. {context}" \
  -F "files=@policy.pdf" \
  -F "files=@faq.txt"
```

### Prompt — `POST /v0/rag/{rag_id}/prompt`
```bash
curl -X POST http://localhost:8000/v0/rag/rag_a1b2c3d4e5f6/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the refund policy?"}'
```

---

## System Prompt Management

Every RAG stores a `system_prompt` field that controls how the LLM behaves when
that RAG is queried. This lets the same RAG engine serve completely different
chatbot personas across multiple websites.

### The `{context}` placeholder

Include `{context}` in the system prompt to control exactly where the retrieved
document chunks are injected. If `{context}` is omitted, context is appended
automatically at the end.

### Example system prompt

```
You are Sara, Safora's friendly virtual assistant.

Guidelines:
- Answer naturally, as if you are part of the Safora team.
- Never say "based on the provided context".
- If you don't know, say: "Please reach out to us at info@safora.se."
- Keep answers concise and friendly.

{context}
```

### Set system prompt — `PATCH /v0/rag/{rag_id}/system-prompt`
```bash
curl -X PATCH http://localhost:8000/v0/rag/rag_a1b2c3d4e5f6/system-prompt \
  -H "Content-Type: application/json" \
  -d '{"system_prompt": "You are Sara. {context}"}'
```

### Prompt resolution priority

1. `system_prompt` in the `/prompt` request body — overrides for one call only
2. System prompt stored on the RAG — the persistent default
3. Built-in default in `llm.py` — used when no custom prompt is set

---

## Switching LLM

Change `LLM_MODEL` in your `.env` file:

| Provider      | Model Value                      |
|---------------|----------------------------------|
| DeepSeek      | `deepseek/deepseek-chat`         |
| Claude        | `anthropic/claude-sonnet-4-6`  |
| OpenAI        | `openai/gpt-4o`                 |
| Local Ollama  | `ollama/llama3`                  |

---

## File Storage

Uploaded files are stored at:
```
data/uploads/<rag_id>/<timestamp>_<filename>
```
Each RAG gets its own directory, making it easy to inspect, back up, or delete.

## Data Persistence

| Data              | Location                |
|-------------------|-------------------------|
| RAG metadata      | `data/rag_metadata.db` (SQLite with WAL) |
| Vector embeddings | `data/chroma_db/` (ChromaDB PersistentClient) |
| Uploaded files    | `data/uploads/` |

---

## Docker Deployment

### Local development with Docker

```bash
cp .env.example .env
# Set LLM_API_KEY in .env
docker-compose up --build
```

The service starts at `http://localhost:8000`. Data is persisted in the `rag_data` Docker volume.

---

### Production — CI/CD via GitHub Actions

On every push to `main` that touches `rag-service/`, the pipeline:
1. **Runs all pytest tests** — deployment is blocked if any test fails.
2. **Builds** a multi-stage Docker image and **pushes** it to Docker Hub (tagged `latest` + `sha-<commit>`).
3. **Deploys** to your VPS with **zero-downtime swap** — starts the new container, waits for it to pass health checks, then stops the old one. Rolls back automatically on failure.

#### Required GitHub Secrets

Go to: **Repo → Settings → Secrets and variables → Actions**

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Your Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token (Account Settings → Security) |
| `VPS_HOST` | VPS IP address or hostname |
| `VPS_USERNAME` | SSH user (e.g. `ubuntu`) |
| `VPS_PORT` | SSH port (usually `22`) |
| `VPS_SSH_PRIVATE_KEY` | Full contents of your `~/.ssh/id_rsa` private key |
| `RAG_SERVICE_ENV` | Full contents of your `.env` file (all vars in one secret) |

#### First-time VPS setup (run once manually)

```bash
# Upload and run the setup script on your VPS
scp scripts/vps-setup.sh user@your.vps.ip:~/
ssh user@your.vps.ip "bash ~/vps-setup.sh"

# Then copy Nginx configs
scp nginx/rag-limits.conf  user@vps:/etc/nginx/conf.d/
scp nginx/rag-service.conf user@vps:/etc/nginx/sites-available/

# Edit the domain name, enable the site, get SSL
sudo nano /etc/nginx/sites-available/rag-service.conf
sudo ln -s /etc/nginx/sites-available/rag-service.conf /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d rag-api.yourdomain.com
```

After this, **just push to `main`** — GitHub Actions handles everything automatically.

---



## Running Tests

```bash
pytest tests/ -v
```

## API Key Authentication

Set `API_KEY_ENABLED=true` and `API_KEY=your_secret` in `.env`. Pass via header:
```
X-API-Key: your_secret
```
Or query param: `?api_key=your_secret`

Health, docs, and OpenAPI endpoints are always accessible without auth.
