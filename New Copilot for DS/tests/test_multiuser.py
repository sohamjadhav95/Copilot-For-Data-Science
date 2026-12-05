import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from backend import agent, auth, memory, storage, turso
from backend.main import app


class TursoAdapterTests(unittest.TestCase):
    def test_normalize_url(self):
        self.assertEqual(turso.normalize_url("libsql://db-org.turso.io/"), "https://db-org.turso.io")
        self.assertEqual(turso.normalize_url("wss://db-org.turso.io/v2/pipeline"), "https://db-org.turso.io")
        self.assertEqual(turso.normalize_url("https://db-org.turso.io"), "https://db-org.turso.io")

    def test_encode_decode_row_baton_and_errors(self):
        mock_client = MagicMock()
        captured = []

        def fake_post(url, headers=None, json=None):
            captured.append((url, headers, json))
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            idx = len(captured)
            if idx == 1:
                resp.json.return_value = {
                    "baton": "baton-1",
                    "base_url": "https://edge-1.turso.io/",
                    "results": [
                        {
                            "type": "ok",
                            "response": {
                                "type": "execute",
                                "result": {
                                    "cols": [
                                        {"name": "id", "decltype": "INTEGER"},
                                        {"name": "label", "decltype": "TEXT"},
                                        {"name": "score", "decltype": "REAL"},
                                        {"name": "raw", "decltype": "BLOB"},
                                        {"name": "empty", "decltype": None},
                                    ],
                                    "rows": [
                                        [
                                            {"type": "integer", "value": "42"},
                                            {"type": "text", "value": "alpha"},
                                            {"type": "float", "value": 3.5},
                                            {"type": "blob", "base64": "YmluMQ"},
                                            {"type": "null"},
                                        ]
                                    ],
                                    "affected_row_count": 1,
                                    "last_insert_rowid": "42",
                                },
                            },
                        }
                    ],
                }
            elif idx == 2:
                resp.json.return_value = {
                    "baton": "baton-1",
                    "results": [{"type": "error", "error": {"message": "UNIQUE constraint failed: users.email"}}],
                }
            else:
                resp.json.return_value = {"baton": None, "results": [{"type": "ok"}]}
            return resp

        mock_client.post.side_effect = fake_post
        with patch("backend.turso.httpx.Client", return_value=mock_client):
            conn = turso.TursoConnection("libsql://my-db.turso.io", auth_token="tok-123")
            cur = conn.execute(
                "SELECT id, label, score, raw, empty FROM items WHERE ok=? AND n=? AND f=? AND b=? AND x IS ?",
                (True, 7, 1.25, b"hi", None),
            )
            args = captured[0][2]["requests"][0]["stmt"]["args"]
            self.assertEqual(
                args,
                [
                    {"type": "integer", "value": "1"},
                    {"type": "integer", "value": "7"},
                    {"type": "float", "value": 1.25},
                    {"type": "blob", "base64": "aGk="},
                    {"type": "null"},
                ],
            )
            self.assertEqual(captured[0][1]["Authorization"], "Bearer tok-123")
            row = cur.fetchone()
            self.assertEqual(row[0], 42)
            self.assertEqual(row["label"], "alpha")
            self.assertEqual(row["score"], 3.5)
            self.assertEqual(row["raw"], b"bin1")
            self.assertIsNone(row["empty"])
            self.assertEqual(dict(row), {"id": 42, "label": "alpha", "score": 3.5, "raw": b"bin1", "empty": None})

            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO users(email) VALUES (?)", ("a@b.com",))
            # Baton and dynamic base_url propagated to second call
            self.assertEqual(captured[1][0], "https://edge-1.turso.io/v2/pipeline")
            self.assertEqual(captured[1][2]["baton"], "baton-1")

            conn.close()
            self.assertEqual(captured[2][2]["requests"], [{"type": "close"}])
            mock_client.close.assert_called_once()


class MultiUserTests(unittest.TestCase):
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
                "SESSION_SECRET": "test-secret-key-for-multiuser-suite",
                "RATE_LIMIT_PER_MIN": "6",
                "RATE_LIMIT_PER_DAY": "60",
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

    def test_auth_lifecycle_and_health(self):
        c = self._client()
        health = c.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok", "storage": "sqlite"})
        head = c.head("/health")
        self.assertEqual(head.status_code, 200)
        self.assertEqual(head.content, b"")
        with patch.object(storage, "connect", side_effect=RuntimeError("storage unavailable")):
            self.assertEqual(c.head("/health").status_code, 503)

        self.assertEqual(c.get("/api/sessions").status_code, 401)
        me = c.get("/api/auth/me").json()
        self.assertTrue(me["auth_required"])
        self.assertIsNone(me["user"])

        reg = c.post("/api/auth/register", json={"email": "Alice@Example.com", "password": "password123", "name": "Alice"})
        self.assertEqual(reg.status_code, 201)
        self.assertEqual(reg.json()["user"]["email"], "alice@example.com")
        self.assertIn(auth.COOKIE_NAME, reg.cookies)

        sessions = c.get("/api/sessions")
        self.assertEqual(sessions.status_code, 200)
        list_s = sessions.json()
        self.assertEqual(len(list_s), 1)
        self.assertEqual(list_s[0]["name"], "My Workspace")
        ws_detail = c.get(f"/api/sessions/{list_s[0]['id']}").json()
        self.assertEqual(ws_detail["messages"], [])
        self.assertEqual(ws_detail["revisions"], [])
        self.assertEqual(ws_detail["datasets"], [])

        dup = c.post("/api/auth/register", json={"email": "alice@example.com", "password": "password123"})
        self.assertEqual(dup.status_code, 409)

        self.assertEqual(c.post("/api/auth/logout").status_code, 200)
        self.assertEqual(c.get("/api/sessions").status_code, 401)

        bad_login = c.post("/api/auth/login", json={"email": "alice@example.com", "password": "wrongpass"})
        self.assertEqual(bad_login.status_code, 401)

        good_login = c.post("/api/auth/login", json={"email": "alice@example.com", "password": "password123"})
        self.assertEqual(good_login.status_code, 200)
        self.assertEqual(c.get("/api/sessions").status_code, 200)

    def test_strict_tenant_isolation_and_memory_recall(self):
        alice = self._client()
        bob = self._client()
        ua = alice.post("/api/auth/register", json={"email": "alice@test.io", "password": "password123", "name": "Alice"}).json()["user"]
        ub = bob.post("/api/auth/register", json={"email": "bob@test.io", "password": "password123", "name": "Bob"}).json()["user"]

        alice_sid = alice.post("/api/sessions", json={"name": "Alice Secret Q4"}).json()["id"]
        alice_q3_sid = alice.post("/api/sessions", json={"name": "Alice Q3 Summary"}).json()["id"]
        bob_sid = bob.post("/api/sessions", json={"name": "Bob Notes"}).json()["id"]

        did = alice.post(
            f"/api/sessions/{alice_sid}/datasets",
            params={"name": "secret.csv"},
            content=b"City,Revenue\nParis,1200\nBerlin,900\n",
        ).json()["id"]
        alice_ws = alice.get(f"/api/sessions/{alice_sid}").json()
        base_rev = alice_ws["datasets"][0]["revision"]

        pid = alice.post(
            f"/api/sessions/{alice_sid}/datasets/{did}/proposals",
            json={"base": base_rev, "plan": {"title": "Raise Paris", "operations": [{"action": "set", "row": 1, "column": "Revenue", "value": 1500}]}},
        ).json()["proposal"]

        fake_artifact = agent.Artifact(
            type="artifact",
            intent="create",
            title="Alice Chart",
            markdown="Summary",
            html="<div>Alice</div>",
            css="",
            javascript="",
        )
        with patch("backend.agent.respond", new=AsyncMock(return_value=fake_artifact)):
            preview = alice.post(
                f"/api/sessions/{alice_sid}/chat",
                json={"prompt": "Make chart", "dataset_id": did, "dataset_revision": base_rev},
            ).json()
        rid = preview["revision"]
        self.assertEqual(alice.post(f"/api/sessions/{alice_sid}/frames/{rid}/ready").status_code, 200)

        # Bob cannot access ANY of Alice's resources
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}").status_code, 404)
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}/datasets/{did}/rows").status_code, 404)
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}/datasets/{did}/export", params={"revision": base_rev}).status_code, 404)
        self.assertEqual(bob.post(f"/api/sessions/{alice_sid}/chat", json={"prompt": "hi"}).status_code, 404)
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}/frames/{rid}").status_code, 404)
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}/outputs/{rid}/code").status_code, 404)
        self.assertEqual(bob.get(f"/api/sessions/{alice_sid}/proposals/{pid}").status_code, 404)
        self.assertEqual(bob.post(f"/api/sessions/{alice_sid}/proposals/{pid}/apply").status_code, 404)
        self.assertEqual(bob.post(f"/api/sessions/{alice_sid}/proposals/{pid}/discard").status_code, 404)

        # Bob cannot reference Alice's workspace explicitly or implicitly via memory.recall
        ref_attempt = bob.post(
            f"/api/sessions/{bob_sid}/chat",
            json={"prompt": "Compare with @Alice Secret Q4", "reference_session_id": alice_sid},
        )
        self.assertEqual(ref_attempt.status_code, 404)

        with storage.connect() as db:
            recalled_for_bob = memory.recall(db, bob_sid, "Compare with Alice Secret Q4 or other workspaces", user_id=ub["id"])
            self.assertFalse(any(c["session_id"] == alice_sid for c in recalled_for_bob))
            recalled_for_alice = memory.recall(db, alice_sid, "Check Alice Q3 Summary", user_id=ua["id"])
            self.assertTrue(any(c["session_id"] == alice_q3_sid for c in recalled_for_alice))
            # Ensure Bob only sees his own sessions in listing
            self.assertNotIn(alice_sid, {s["id"] for s in bob.get("/api/sessions").json()})

    def test_per_user_rate_limit_and_proxy_origin(self):
        with patch.dict(os.environ, {"RATE_LIMIT_PER_MIN": "2", "PUBLIC_ORIGIN": "https://app.example.hf.space"}):
            alice = self._client()
            bob = self._client()
            alice.post("/api/auth/register", json={"email": "r1@test.io", "password": "password123"})
            bob.post("/api/auth/register", json={"email": "r2@test.io", "password": "password123"})
            asid = alice.post("/api/sessions", json={"name": "A1"}).json()["id"]
            bsid = bob.post("/api/sessions", json={"name": "B1"}).json()["id"]

            reply = agent.Reply(type="markdown", markdown="ok")
            with patch("backend.agent.respond", new=AsyncMock(return_value=reply)):
                # Also verify HTTPS reverse-proxy Origin passes
                proxy_headers = {"X-Forwarded-Proto": "https", "Origin": "https://app.example.hf.space"}
                self.assertEqual(alice.post(f"/api/sessions/{asid}/chat", json={"prompt": "one"}, headers=proxy_headers).status_code, 200)
                self.assertEqual(alice.post(f"/api/sessions/{asid}/chat", json={"prompt": "two"}).status_code, 200)
                limited = alice.post(f"/api/sessions/{asid}/chat", json={"prompt": "three"})
                self.assertEqual(limited.status_code, 429)
                # Bob has his own independent quota
                self.assertEqual(bob.post(f"/api/sessions/{bsid}/chat", json={"prompt": "one"}).status_code, 200)

    def test_admin_llm_settings_db_override(self):
        alice = self._client()
        bob = self._client()
        alice.post("/api/auth/register", json={"email": "alice@admin.io", "password": "password123"})
        bob.post("/api/auth/register", json={"email": "bob@admin.io", "password": "password123"})

        self.assertTrue(alice.get("/api/auth/me").json()["is_admin"])
        self.assertFalse(bob.get("/api/auth/me").json()["is_admin"])

        self.assertEqual(bob.get("/api/admin/llm").status_code, 403)
        self.assertEqual(
            bob.post("/api/admin/llm", json={"base_url": "https://openrouter.ai/api/v1", "model": "x"}).status_code,
            403,
        )

        saved = alice.post(
            "/api/admin/llm",
            json={
                "base_url": "https://openrouter.ai/api/v1",
                "model": "openai/gpt-4o-mini",
                "api_key": "sk-test-secret-9999",
            },
        )
        self.assertEqual(saved.status_code, 200)
        body = saved.json()
        self.assertEqual(body["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(body["model"], "openai/gpt-4o-mini")
        self.assertTrue(body["has_api_key"])
        self.assertEqual(body["api_key_hint"], "••••9999")
        self.assertEqual(body["source"], "database")
        self.assertNotIn("sk-test-secret-9999", json.dumps(body))

        # Raw stored API key is encrypted in DB
        with storage.connect() as db:
            raw_stored = db.execute("SELECT value FROM app_settings WHERE key='llm_api_key'").fetchone()["value"]
        self.assertTrue(raw_stored.startswith("enc1$"))
        self.assertNotIn("sk-test-secret-9999", raw_stored)

        # agent.configuration() immediately picks up decrypted DB values
        cfg = agent.configuration()
        self.assertEqual(cfg["base"], "https://openrouter.ai/api/v1")
        self.assertEqual(cfg["model"], "openai/gpt-4o-mini")
        self.assertEqual(cfg["key"], "sk-test-secret-9999")

        status_res = alice.get("/api/status").json()
        self.assertTrue(status_res["configured"])
        self.assertEqual(status_res["model"], "openai/gpt-4o-mini")

        # Reset reverts to env defaults
        reset = alice.post("/api/admin/llm/reset")
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.json()["source"], "env")
        self.assertFalse(reset.json()["has_api_key"])
        self.assertEqual(agent.configuration()["key"], "")

        # ADMIN_EMAIL transfers privilege
        with patch.dict(os.environ, {"ADMIN_EMAIL": "bob@admin.io"}):
            self.assertEqual(alice.get("/api/admin/llm").status_code, 403)
            self.assertEqual(bob.get("/api/admin/llm").status_code, 200)

    def test_workspace_rename_cascading_delete_and_auth_ratelimit(self):
        alice = self._client()
        bob = self._client()
        alice.post("/api/auth/register", json={"email": "w1@test.io", "password": "password123"})
        bob.post("/api/auth/register", json={"email": "w2@test.io", "password": "password123"})

        sid = alice.post("/api/sessions", json={"name": "Draft Q1"}).json()["id"]
        did = alice.post(f"/api/sessions/{sid}/datasets", params={"name": "q1.csv"}, content=b"A,B\n1,2\n").json()["id"]
        rev = alice.get(f"/api/sessions/{sid}").json()["datasets"][0]["revision"]
        alice.post(
            f"/api/sessions/{sid}/datasets/{did}/proposals",
            json={"base": rev, "plan": {"title": "Update", "operations": [{"action": "set", "row": 1, "column": "B", "value": 9}]}},
        ).raise_for_status()

        # Bob cannot rename or delete Alice's workspace
        self.assertEqual(bob.patch(f"/api/sessions/{sid}", json={"name": "Stolen"}).status_code, 404)
        self.assertEqual(bob.delete(f"/api/sessions/{sid}").status_code, 404)

        # Alice can rename and cleanly delete workspace with cascading child rows
        ren = alice.patch(f"/api/sessions/{sid}", json={"name": "Final Q1"})
        self.assertEqual(ren.status_code, 200)
        self.assertEqual(alice.get(f"/api/sessions/{sid}").json()["name"], "Final Q1")

        dele = alice.delete(f"/api/sessions/{sid}")
        self.assertEqual(dele.status_code, 200)
        self.assertEqual(alice.get(f"/api/sessions/{sid}").status_code, 404)
        self.assertEqual(alice.delete(f"/api/sessions/{sid}").status_code, 404)

        # Login brute-force protection returns 429 after 20 failed attempts from same IP
        for _ in range(20):
            res = bob.post("/api/auth/login", json={"email": "w2@test.io", "password": "wrongpassword"})
            self.assertEqual(res.status_code, 401)
        blocked = bob.post("/api/auth/login", json={"email": "w2@test.io", "password": "password123"})
        self.assertEqual(blocked.status_code, 429)


if __name__ == "__main__":
    unittest.main()
