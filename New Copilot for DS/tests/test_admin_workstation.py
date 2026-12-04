import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from backend import agent, auth, storage
from backend.main import app


class AdminWorkstationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        auth.limiter.reset()
        auth.auth_limiter.reset()
        storage.invalidate_caches()
        self.addCleanup(auth.limiter.reset)
        self.addCleanup(auth.auth_limiter.reset)
        self.addCleanup(storage.invalidate_caches)
        self.env = patch.dict(
            os.environ,
            {
                "COPILOT_STORAGE": self.tmp.name,
                "AUTH_REQUIRED": "1",
                "ADMIN_EMAIL": "mail.sohamjadhav@gmail.com",
                "SESSION_SECRET": "admin-workstation-test-secret",
                "RATE_LIMIT_PER_MIN": "6",
                "RATE_LIMIT_PER_DAY": "60",
                "EMAIL_VERIFY_REQUIRED": "0",
                "LLM_API_KEY": "",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def _client(self) -> TestClient:
        c = TestClient(app)
        c.__enter__()
        self.addCleanup(c.__exit__, None, None, None)
        c.headers.update({"X-Workspace-Request": "1"})
        return c

    def test_admin_email_lock_and_non_admin_forbidden(self):
        bob = self._client()
        soham = self._client()
        # Even though Bob registers first, ADMIN_EMAIL locks admin to mail.sohamjadhav@gmail.com
        bob.post("/api/auth/register", json={"email": "bob@user.com", "password": "password123"})
        soham.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})

        self.assertFalse(bob.get("/api/auth/me").json()["is_admin"])
        self.assertTrue(soham.get("/api/auth/me").json()["is_admin"])

        for method, path in [
            ("GET", "/api/admin/overview"),
            ("GET", "/api/admin/users"),
            ("GET", "/api/admin/activity"),
            ("GET", "/api/admin/keys"),
            ("GET", "/api/admin/limits"),
            ("GET", "/api/admin/email"),
        ]:
            self.assertEqual(bob.request(method, path).status_code, 403)
            self.assertEqual(soham.request(method, path).status_code, 200)

    def test_overview_activity_telemetry_and_csv_export(self):
        admin = self._client()
        bob = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})
        bob.post("/api/auth/register", json={"email": "bob@user.com", "password": "password123", "name": "Bob"})

        bob_sid = bob.post("/api/sessions", json={"name": "Bob Work"}).json()["id"]
        bob.post(f"/api/sessions/{bob_sid}/datasets", params={"name": "sales.csv"}, content=b"Region,Rev\nWest,100\n")

        # Add a key and mock httpx.AsyncClient.post to simulate real token telemetry
        admin.post(
            "/api/admin/keys",
            json={
                "label": "Groq Main",
                "base_url": "https://api.groq.com/openai/v1",
                "model": "openai/gpt-oss-120b",
                "api_key": "gsk_live_key_1111",
                "priority": 10,
            },
        )
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.is_success = True
        fake_resp.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"type": "markdown", "markdown": "Total is 100."})}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        }
        mock_async_client = MagicMock()
        mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
        mock_async_client.__aexit__ = AsyncMock(return_value=False)
        mock_async_client.post = AsyncMock(return_value=fake_resp)

        with patch("backend.agent.httpx.AsyncClient", return_value=mock_async_client):
            res = bob.post(f"/api/sessions/{bob_sid}/chat", json={"prompt": "Summarize"})
        self.assertEqual(res.status_code, 200)

        ov = admin.get("/api/admin/overview").json()
        self.assertEqual(ov["total_users"], 2)
        self.assertGreaterEqual(ov["calls_today"], 1)
        self.assertEqual(ov["tokens_today"], 165)
        self.assertEqual(ov["daily"][-1]["calls"], ov["calls_today"])

        act = admin.get("/api/admin/activity").json()
        events = [item["event_type"] for item in act["items"]]
        self.assertIn("register", events)
        self.assertIn("upload", events)
        self.assertIn("chat", events)
        chat_row = next(i for i in act["items"] if i["event_type"] == "chat")
        self.assertEqual(chat_row["prompt_tokens"], 120)
        self.assertEqual(chat_row["completion_tokens"], 45)
        self.assertEqual(chat_row["model"], "openai/gpt-oss-120b")

        csv_res = admin.get("/api/admin/activity/export")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("bob@user.com", csv_res.text)

    def test_user_suspension_force_logout_and_custom_quota(self):
        admin = self._client()
        bob = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})
        bob_uid = bob.post("/api/auth/register", json={"email": "bob@user.com", "password": "password123"}).json()["user"]["id"]
        bob_sid = bob.post("/api/sessions", json={"name": "B"}).json()["id"]

        # Force logout bumps token_version -> active cookie becomes 401 immediately
        admin.patch(f"/api/admin/users/{bob_uid}", json={"force_logout": True}).raise_for_status()
        self.assertEqual(bob.get("/api/sessions").status_code, 401)
        self.assertEqual(bob.post("/api/auth/login", json={"email": "bob@user.com", "password": "password123"}).status_code, 200)

        # Suspend user -> active cookie invalidated (401) & login blocked (403)
        admin.patch(f"/api/admin/users/{bob_uid}", json={"status": "suspended"}).raise_for_status()
        self.assertEqual(bob.get("/api/sessions").status_code, 401)
        self.assertEqual(bob.post("/api/auth/login", json={"email": "bob@user.com", "password": "password123"}).status_code, 403)

        # Reactivate & set per-user daily quota = 1
        admin.patch(f"/api/admin/users/{bob_uid}", json={"status": "active", "rate_limit_day": 1}).raise_for_status()
        self.assertEqual(bob.post("/api/auth/login", json={"email": "bob@user.com", "password": "password123"}).status_code, 200)

        with patch("backend.agent.respond", new=AsyncMock(return_value=agent.Reply(type="markdown", markdown="ok"))):
            self.assertEqual(bob.post(f"/api/sessions/{bob_sid}/chat", json={"prompt": "first"}).status_code, 200)
            second = bob.post(f"/api/sessions/{bob_sid}/chat", json={"prompt": "second"})
            self.assertEqual(second.status_code, 429)

        # rate_limited event was recorded
        act = admin.get("/api/admin/activity", params={"event_type": "rate_limited"}).json()
        self.assertEqual(act["total"], 1)

    def test_multi_key_rotation_and_429_failover(self):
        admin = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})
        sid = admin.post("/api/sessions", json={"name": "Failover"}).json()["id"]

        admin.post(
            "/api/admin/keys",
            json={
                "label": "Key A",
                "base_url": "https://api.groq.com/openai/v1",
                "model": "openai/gpt-oss-120b",
                "api_key": "gsk_primary_1111",
                "priority": 10,
            },
        ).raise_for_status()
        keys_res = admin.post(
            "/api/admin/keys",
            json={
                "label": "Key B",
                "base_url": "https://api.groq.com/openai/v1",
                "model": "openai/gpt-oss-20b",
                "api_key": "gsk_standby_2222",
                "priority": 20,
            },
        ).json()["items"]
        self.assertEqual(len(keys_res), 2)
        key_a, key_b = keys_res[0], keys_res[1]
        self.assertEqual(key_a["api_key_hint"], "••••1111")

        # Promote Key B -> Key B becomes #1
        rotated_list = admin.patch(f"/api/admin/keys/{key_b['id']}", json={"make_primary": True, "api_key": "gsk_rotated_9999"}).json()["items"]
        self.assertEqual(rotated_list[0]["id"], key_b["id"])
        self.assertEqual(rotated_list[0]["api_key_hint"], "••••9999")

        # Simulate Key B returning 429 (without Retry-After), failing over automatically to Key A
        seen_auth_headers = []

        async def fake_post(url, headers=None, json=None):
            seen_auth_headers.append(headers["Authorization"])
            r = MagicMock()
            if headers["Authorization"].endswith("gsk_rotated_9999"):
                r.status_code = 429
                r.is_success = False
                r.headers = {}
                return r
            r.status_code = 200
            r.is_success = True
            r.headers = {}
            r.json.return_value = {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"type":"markdown","markdown":"Failover ok"}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
            return r

        mock_async_client = MagicMock()
        mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
        mock_async_client.__aexit__ = AsyncMock(return_value=False)
        mock_async_client.post = AsyncMock(side_effect=fake_post)

        with patch("backend.agent.httpx.AsyncClient", return_value=mock_async_client):
            res = admin.post(f"/api/sessions/{sid}/chat", json={"prompt": "hello"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(seen_auth_headers), 2)
        self.assertTrue(seen_auth_headers[0].endswith("gsk_rotated_9999"))
        self.assertTrue(seen_auth_headers[1].endswith("gsk_primary_1111"))

        after = admin.get("/api/admin/keys").json()["items"]
        after_b = next(i for i in after if i["id"] == key_b["id"])
        after_a = next(i for i in after if i["id"] == key_a["id"])
        self.assertIn("rate limit", (after_b["last_error"] or "").lower())
        self.assertEqual(after_a["tokens_total"], 60)
        self.assertIsNone(after_a["last_error"])

    def test_global_limits_and_email_otp_flow(self):
        admin = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})

        # Global upload cap = 1 MB
        admin.post(
            "/api/admin/limits",
            json={"rate_limit_per_min": 10, "rate_limit_per_day": 100, "max_upload_mb": 1},
        ).raise_for_status()
        status_json = admin.get("/api/status").json()
        self.assertEqual(status_json["max_upload_bytes"], 1024 * 1024)

        # Test Email OTP registration & verification flow
        sent_codes = []
        with patch.dict(
            os.environ,
            {
                "EMAIL_VERIFY_REQUIRED": "1",
                "SMTP_HOST": "smtp.gmail.com",
                "SMTP_USER": "mail.sohamjadhav@gmail.com",
                "SMTP_PASS": "app-password",
            },
        ), patch("backend.mailer.send_verification_code", side_effect=lambda to, code: sent_codes.append((to, code))):
            new_user = self._client()
            reg = new_user.post(
                "/api/auth/register",
                json={"email": "verifyme@example.com", "password": "password123", "name": "Verifier"},
            )
            self.assertEqual(reg.status_code, 202)
            self.assertTrue(reg.json()["verification_required"])
            self.assertNotIn(auth.COOKIE_NAME, reg.cookies)
            self.assertEqual(len(sent_codes), 1)
            code = sent_codes[0][1]

            # Cannot sign in before verifying
            pre_login = new_user.post("/api/auth/login", json={"email": "verifyme@example.com", "password": "password123"})
            self.assertEqual(pre_login.status_code, 403)
            self.assertTrue(pre_login.json()["verification_required"])

            # Wrong code rejected
            bad_code = new_user.post("/api/auth/verify-email", json={"email": "verifyme@example.com", "code": "000000" if code != "000000" else "999999"})
            self.assertEqual(bad_code.status_code, 400)

            # Correct code verifies, sets cookie, and creates one clean starter workspace
            ok_code = new_user.post("/api/auth/verify-email", json={"email": "verifyme@example.com", "code": code})
            self.assertEqual(ok_code.status_code, 200)
            self.assertIn(auth.COOKIE_NAME, ok_code.cookies)
            sessions_list = new_user.get("/api/sessions").json()
            self.assertEqual(len(sessions_list), 1)
            self.assertEqual(sessions_list[0]["name"], "My Workspace")
            self.assertEqual(new_user.get(f"/api/sessions/{sessions_list[0]['id']}").json()["messages"], [])

    def test_brevo_http_mailer_and_admin_test_endpoint(self):
        admin = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})

        saved = admin.post(
            "/api/admin/email",
            json={
                "brevo_api_key": "xkeysib-test-secret-4321",
                "email_from": "mail.sohamjadhav@gmail.com",
                "require_verification": True,
            },
        )
        self.assertEqual(saved.status_code, 200)
        body = saved.json()
        self.assertTrue(body["configured"])
        self.assertTrue(body["verification_enabled"])
        self.assertEqual(body["brevo_hint"], "••••4321")
        self.assertNotIn("xkeysib-test-secret-4321", json.dumps(body))

        with storage.connect() as db:
            stored = db.execute("SELECT value FROM app_settings WHERE key='brevo_api_key'").fetchone()["value"]
        self.assertTrue(stored.startswith("enc1$"))

        captured = []

        def fake_post(url, headers=None, json=None, timeout=None):
            captured.append((url, headers, json))
            r = MagicMock()
            r.is_success = True
            r.status_code = 201
            return r

        with patch("backend.mailer.httpx.post", side_effect=fake_post):
            res = admin.post("/api/admin/email/test").json()
        self.assertTrue(res["ok"])
        self.assertEqual(res["to"], "mail.sohamjadhav@gmail.com")
        self.assertEqual(captured[0][0], "https://api.brevo.com/v3/smtp/email")
        self.assertEqual(captured[0][1]["api-key"], "xkeysib-test-secret-4321")
        self.assertEqual(captured[0][2]["sender"]["email"], "mail.sohamjadhav@gmail.com")
        self.assertEqual(captured[0][2]["to"], [{"email": "mail.sohamjadhav@gmail.com"}])

    def test_admin_password_reset_and_cache_invalidation(self):
        admin = self._client()
        bob = self._client()
        admin.post("/api/auth/register", json={"email": "mail.sohamjadhav@gmail.com", "password": "password123"})
        bob_uid = bob.post("/api/auth/register", json={"email": "bob@user.com", "password": "password123"}).json()["user"]["id"]

        # Warm settings cache, then update max_upload_mb and verify upload cap respects it
        self.assertEqual(admin.get("/api/status").json()["max_upload_bytes"], 10 * 1024 * 1024)
        admin.post("/api/admin/limits", json={"rate_limit_per_min": 5, "rate_limit_per_day": 50, "max_upload_mb": 2}).raise_for_status()
        self.assertEqual(admin.get("/api/status").json()["max_upload_bytes"], 2 * 1024 * 1024)

        # Admin resets Bob's password -> old session cookie revoked immediately, new password works
        admin.patch(f"/api/admin/users/{bob_uid}", json={"new_password": "newpassword999"}).raise_for_status()
        self.assertEqual(bob.get("/api/sessions").status_code, 401)
        self.assertEqual(bob.post("/api/auth/login", json={"email": "bob@user.com", "password": "password123"}).status_code, 401)
        self.assertEqual(bob.post("/api/auth/login", json={"email": "bob@user.com", "password": "newpassword999"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
