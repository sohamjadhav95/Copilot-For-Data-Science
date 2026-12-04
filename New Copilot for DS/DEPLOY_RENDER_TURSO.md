# Deploying Copilot for DS (Free Multi-User on Render + Turso)

Since Hugging Face Docker Spaces now require a paid PRO plan, **Render Free Web Service** + **Turso Free** is the best \$0/month multi-user hosting stack (no credit card required):

- **Render Free Web Service:** Docker runtime, **750 free hours/month**, **512 MB RAM**, public HTTPS URL `https://<service>.onrender.com`
- **Turso Free Tier:** **5 GB** persistent libSQL/SQLite storage (already provisioned & initialized)
- **UptimeRobot Free Tier:** Pings `/health` every **10 minutes** so Render never hits its 15-minute idle spin-down

> [!CAUTION]
> **Security:** If you pasted your Turso Auth Token in chat, rotate/revoke it in your **Turso Dashboard -> Database -> Tokens** and generate a fresh token before deploying to Render.

---

## 1. Push Code to GitHub

Push this project to a GitHub repository.
- If you push the parent folder `Copilot-For-Data-Science`, set **Root Directory** to `New Copilot for DS` in Render.
- If you push `New Copilot for DS` as the repo root, leave **Root Directory** blank.

---

## 2. Deploy on Render (No Credit Card Required)

1. Go to [dashboard.render.com](https://dashboard.render.com/) -> **New +** -> **Web Service** (or **Blueprint** using `render.yaml`).
2. Connect your GitHub repo and choose:
   - **Language / Runtime:** `Docker`
   - **Instance Type:** `Free` (`$0/month`, 750 hrs/mo)
   - **Health Check Path:** `/health`
3. Under **Environment Variables**, add the 4 secret values (non-secret defaults are already in `Dockerfile` and `render.yaml`):

| Variable | Value |
| :--- | :--- |
| `TURSO_DATABASE_URL` | `libsql://<your-db>-<your-org>.turso.io` |
| `TURSO_AUTH_TOKEN` | `<freshly-rotated-turso-token>` |
| `SESSION_SECRET` | Output of `python -c "import secrets; print(secrets.token_hex(32))"` |
| `LLM_API_KEY` | Your Groq API key (`gsk_...`) |

Optional overrides:
- `ADMIN_EMAIL`: Comma-separated admin email(s) allowed to edit provider settings in the UI (if unset, the **first registered user** is automatically Admin)
- `PUBLIC_ORIGIN`: `https://<your-service>.onrender.com`
- `RATE_LIMIT_PER_MIN`: `6`
- `RATE_LIMIT_PER_DAY`: `60`
- `MAX_UPLOAD_MB`: `5`

4. Click **Deploy Web Service**. Once live, open `https://<your-service>.onrender.com` and create your admin account (`mail.sohamjadhav@gmail.com` is configured as `ADMIN_EMAIL`).
5. **Admin Workstation (Users, Usage, Multi-Key Rotation, Quotas, & Email OTP):**
   - Sign in as Admin -> click **Admin** in the top bar.
   - Monitor user activity, token usage, storage, suspend/activate accounts, set custom per-user quotas, rotate provider keys with automatic `429` failover, and enable **Email Verification (OTP)** under **Providers & Keys -> Email OTP Verification**.
   - *(Important: Render Free blocks outbound SMTP ports 465/587, so paste a free **Brevo API key** (`300 emails/day`, works with `mail.sohamjadhav@gmail.com`) or **Resend** API key, click **Send Test Email**, then check **Require 6-digit email verification**.)*

---

## 3. Keep Render Awake with UptimeRobot (Free)

Render's free web services sleep after **15 minutes** without traffic (causing a ~60s cold start on the next visit). Since Render gives **750 free hours/month** (~31 days), a single service can stay warm 24/7 within the free quota:

1. Create a free monitor at [uptimerobot.com](https://uptimerobot.com/).
2. **Monitor Type:** `HTTP(s)`
3. **URL:** `https://<your-service>.onrender.com/health`
4. **Monitoring Interval:** `10` minutes (must be under Render's 15-minute sleep threshold).

`/health` runs a lightweight `SELECT 1` against Turso and returns `{"status":"ok","storage":"turso"}`.
