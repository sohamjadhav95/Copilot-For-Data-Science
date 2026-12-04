"""Email delivery (Gmail/SMTP or Resend) for account verification codes."""
from __future__ import annotations

from email.message import EmailMessage
import os
import smtplib
import ssl

import httpx

from . import auth, storage

EMAIL_SETTING_KEYS = (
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

    sender = (db_cfg.get("email_from") or os.getenv("EMAIL_FROM", "") or smtp_user).strip()
    verify_raw = (db_cfg.get("email_verify_required") or os.getenv("EMAIL_VERIFY_REQUIRED", "")).strip().lower()
    return {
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
    return bool(c["resend_api_key"] or (c["smtp_host"] and c["smtp_user"] and c["smtp_pass"]))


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
    sender = cfg["email_from"] or cfg["smtp_user"] or "Copilot for DS <onboarding@resend.dev>"
    subject = f"{code} is your Copilot for DS verification code"
    body = (
        f"Your Copilot for DS verification code is: {code}\n\n"
        "This code expires in 10 minutes.\n"
        "If you did not request this, you can safely ignore this email."
    )
    if cfg["resend_api_key"]:
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {cfg['resend_api_key']}"},
            json={"from": sender, "to": [to_email], "subject": subject, "text": body},
            timeout=15.0,
        )
        if not resp.is_success:
            raise RuntimeError(f"Email provider returned HTTP {resp.status_code}.")
        return

    if cfg["smtp_host"] and cfg["smtp_user"] and cfg["smtp_pass"]:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = to_email
        msg.set_content(body)
        ctx = ssl.create_default_context()
        if cfg["smtp_port"] == 465:
            with smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"], timeout=15, context=ctx) as server:
                server.login(cfg["smtp_user"], cfg["smtp_pass"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=15) as server:
                server.starttls(context=ctx)
                server.login(cfg["smtp_user"], cfg["smtp_pass"])
                server.send_message(msg)
        return

    raise RuntimeError("Email delivery is not configured.")
