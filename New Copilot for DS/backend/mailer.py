"""Email delivery (Brevo/Resend HTTPS API or SMTP) for account verification codes."""
from __future__ import annotations

from email.message import EmailMessage
from email.utils import parseaddr
import os
import smtplib
import ssl

import httpx

from . import auth, storage

EMAIL_SETTING_KEYS = (
    "brevo_api_key",
    "resend_api_key",
    "smtp_host",
    "smtp_port",
    "smtp_user",
    "smtp_pass",
    "email_from",
    "email_verify_required",
)


def email_config() -> dict:
    db_cfg = storage.get_settings(EMAIL_SETTING_KEYS)
    raw_brevo = db_cfg.get("brevo_api_key")
    brevo_key = (auth.decrypt_secret(raw_brevo) if raw_brevo else os.getenv("BREVO_API_KEY", "")).strip()

    raw_resend = db_cfg.get("resend_api_key")
    resend_key = (auth.decrypt_secret(raw_resend) if raw_resend else os.getenv("RESEND_API_KEY", "")).strip()

    smtp_host = (db_cfg.get("smtp_host") or os.getenv("SMTP_HOST", "")).strip()
    raw_port = (db_cfg.get("smtp_port") or os.getenv("SMTP_PORT", "587")).strip()
    try:
        smtp_port = int(raw_port)
    except ValueError:
        smtp_port = 587
    smtp_user = (db_cfg.get("smtp_user") or os.getenv("SMTP_USER", "")).strip()
    raw_pass = db_cfg.get("smtp_pass")
    smtp_pass = (auth.decrypt_secret(raw_pass) if raw_pass else os.getenv("SMTP_PASS", "")).strip()

    default_admin = os.getenv("ADMIN_EMAIL", "mail.sohamjadhav@gmail.com").split(",")[0].strip()
    sender = (db_cfg.get("email_from") or os.getenv("EMAIL_FROM", "") or smtp_user or default_admin).strip()
    verify_raw = (db_cfg.get("email_verify_required") or os.getenv("EMAIL_VERIFY_REQUIRED", "")).strip().lower()
    return {
        "brevo_api_key": brevo_key,
        "resend_api_key": resend_key,
        "smtp_host": smtp_host,
        "smtp_port": smtp_port,
        "smtp_user": smtp_user,
        "smtp_pass": smtp_pass,
        "email_from": sender,
        "verify_raw": verify_raw,
    }


def is_configured(cfg: dict | None = None) -> bool:
    c = cfg or email_config()
    return bool(c["brevo_api_key"] or c["resend_api_key"] or (c["smtp_host"] and c["smtp_user"] and c["smtp_pass"]))


def verification_enabled() -> bool:
    cfg = email_config()
    raw = cfg["verify_raw"]
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return is_configured(cfg)


def send_verification_code(to_email: str, code: str) -> None:
    cfg = email_config()
    subject = f"{code} is your Copilot for DS verification code"
    body = (
        f"Your Copilot for DS verification code is: {code}\n\n"
        "This code expires in 10 minutes.\n"
        "If you did not request this, you can safely ignore this email."
    )

    if cfg["brevo_api_key"]:
        disp_name, addr = parseaddr(cfg["email_from"])
        sender_email = addr or os.getenv("ADMIN_EMAIL", "mail.sohamjadhav@gmail.com").split(",")[0].strip()
        resp = httpx.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={"api-key": cfg["brevo_api_key"], "Content-Type": "application/json"},
            json={
                "sender": {"name": disp_name or "Copilot for DS", "email": sender_email},
                "to": [{"email": to_email}],
                "subject": subject,
                "textContent": body,
            },
            timeout=15.0,
        )
        if not resp.is_success:
            raise RuntimeError(f"Brevo returned HTTP {resp.status_code}: {resp.text[:140]}")
        return

    if cfg["resend_api_key"]:
        sender = cfg["email_from"] if "@" in cfg["email_from"] else "Copilot for DS <onboarding@resend.dev>"
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {cfg['resend_api_key']}"},
            json={"from": sender, "to": [to_email], "subject": subject, "text": body},
            timeout=15.0,
        )
        if not resp.is_success:
            raise RuntimeError(f"Resend returned HTTP {resp.status_code}: {resp.text[:140]}")
        return

    if cfg["smtp_host"] and cfg["smtp_user"] and cfg["smtp_pass"]:
        sender = cfg["email_from"] or cfg["smtp_user"]
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = to_email
        msg.set_content(body)
        ctx = ssl.create_default_context()
        try:
            if cfg["smtp_port"] == 465:
                with smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"], timeout=10, context=ctx) as server:
                    server.login(cfg["smtp_user"], cfg["smtp_pass"])
                    server.send_message(msg)
            else:
                with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=10) as server:
                    server.starttls(context=ctx)
                    server.login(cfg["smtp_user"], cfg["smtp_pass"])
                    server.send_message(msg)
        except (TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"SMTP connection failed ({exc}). Note: Render Free blocks outbound SMTP ports 465/587 — use Brevo or Resend HTTPS API instead."
            ) from exc
        return

    raise RuntimeError("Email delivery is not configured.")
