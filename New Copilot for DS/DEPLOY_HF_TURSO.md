> [!NOTE]
> Hugging Face Docker Spaces now require a paid **PRO** plan. For \$0/month Docker hosting without a credit card, use [DEPLOY_RENDER_TURSO.md](./DEPLOY_RENDER_TURSO.md) (Render Free + Turso + UptimeRobot) instead.

# Deploying Copilot for DS (Free Multi-User on Hugging Face Spaces + Turso)

This guide deploys **Copilot for DS** as a \$0/month multi-user web app using:
- **Hugging Face Spaces (`cpu-basic`, Free):** 2 vCPU, **16 GB RAM**, public URL `https://<username>-<space-name>.hf.space`
- **Turso (Free tier):** **5 GB** persistent libSQL/SQLite storage (survives all Space restarts & rebuilds)
- **UptimeRobot (Free tier):** Pings `/health` to keep the Space awake

---

## 1. Create a Free Turso Database (5 GB Persistent Storage)

1. Sign in at [turso.tech](https://turso.tech/) and create a database (for example `copilot-ds`).
2. Copy your **Database URL** (`libsql://<db>-<org>.turso.io`).
3. Generate a read/write **Auth Token** and copy it.

---

## 2. Create a Docker Space on Hugging Face

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Space SDK -> Docker (Blank)** and **CPU basic (Free)**.
3. Clone your new Space repo and copy the project files into it (keeping `Dockerfile`, `.dockerignore`, `requirements.txt`, `backend/`, `frontend/`, `example/`).
4. Add this YAML block at the very top of your Space's `README.md`:

```yaml
---
title: Copilot for DS
emoji: 📊
colorFrom: blue
colorTo: slate
sdk: docker
app_port: 7860
---
```

---

## 3. Add Space Secrets (**Settings -> Variables and secrets**)

Add these **Secrets** (never commit them to git):

| Secret Name | Value |
| :--- | :--- |
| `TURSO_DATABASE_URL` | `libsql://<db>-<org>.turso.io` |
| `TURSO_AUTH_TOKEN` | `<your-turso-auth-token>` |
| `SESSION_SECRET` | Random 32+ char string (e.g. output of `python -c "import secrets; print(secrets.token_hex(32))"`) |
| `LLM_API_KEY` | Your Groq API key (`gsk_...`) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `openai/gpt-oss-120b` |

Optional **Variables**:
- `PUBLIC_ORIGIN`: `https://<username>-<space-name>.hf.space`
- `RATE_LIMIT_PER_MIN`: `6` (default; helps protect Groq's 8,000 TPM free limit)
- `RATE_LIMIT_PER_DAY`: `60`
- `MAX_UPLOAD_MB`: `5`

Once pushed, Hugging Face builds the Docker image automatically and serves it at:
`https://<username>-<space-name>.hf.space`

> **Tip:** Share the direct `https://<username>-<space-name>.hf.space` URL with users (rather than the `huggingface.co/spaces/...` wrapper page) so first-party `SameSite=Lax` auth cookies work cleanly in all browsers.

---

## 4. Keep the Space Awake with UptimeRobot (Free)

Free HF Spaces sleep after ~48 hours without HTTP traffic. To keep it warm:

1. Create a free monitor at [uptimerobot.com](https://uptimerobot.com/).
2. **Monitor Type:** `HTTP(s)`
3. **URL:** `https://<username>-<space-name>.hf.space/health`
4. **Interval:** `30` to `60` minutes (no need to poll every 5 minutes — HF's sleep window is 48 hours).

`/health` runs a quick `SELECT 1` check and returns `{"status":"ok","storage":"turso"}`.
