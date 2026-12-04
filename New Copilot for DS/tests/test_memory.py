import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend import agent, analysis, data, memory, storage
from backend.main import app


class CrossSessionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"COPILOT_STORAGE": self.tmp.name, "LLM_API_KEY": "test-key"})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.client.headers.update({"X-Workspace-Request": "1"})

        self.alpha = self.client.post("/api/sessions", json={"name": "Alpha Sales"}).json()["id"]
        self.alpha_did = self.client.post(
            f"/api/sessions/{self.alpha}/datasets",
            params={"name": "alpha_sales.csv"},
            content=b"Region,Revenue\nNorth,100\nSouth,200\n",
        ).json()["id"]

        # Seed a ready artifact + assistant finding in Alpha Sales
        with storage.connect() as db:
            ds = storage.dataset(db, self.alpha, self.alpha_did)
            plan = analysis.AnalysisPlan(
                title="Alpha Revenue Split",
                design="Clean Stripe hairline bars.",
                queries=[analysis.Query(name="summary", sql="SELECT SUM(Revenue) AS total_rev FROM data")],
            )
            executed = analysis.execute(plan, ds)
            art = agent.Artifact(
                type="artifact",
                intent="create",
                title="Alpha Revenue Split",
                markdown="Alpha revenue totaled $300 across 2 regions.",
                html="<main class='ds-page'><section id='kpis'></section></main>",
                css="",
                javascript="DS.kpis('#kpis',[{label:'Total',value:'$300'}])",
                execution="analysis",
                analysis=executed,
                design_brief=plan.design,
            )
            rid = storage.create_revision(db, self.alpha, ds["revision"], art, published=True)
            storage.message(db, self.alpha, "assistant", "Alpha revenue totaled $300 across 2 regions.", rid)

        self.beta = self.client.post("/api/sessions", json={"name": "Beta Ops"}).json()["id"]
        self.beta_did = self.client.post(
            f"/api/sessions/{self.beta}/datasets",
            params={"name": "beta_tickets.csv"},
            content=b"Team,Tickets\nCore,5\nBilling,10\n",
        ).json()["id"]

    def test_normal_prompts_have_zero_cross_session_contamination(self):
        normal_prompts = [
            "pie by symbol",
            "What is total tickets?",
            "Increase Tickets by 10%",
            "Build a dashboard.",
            "Add a filter to this dashboard",
            "Revise this dashboard",
        ]
        with storage.connect() as db:
            ds = storage.dataset(db, self.beta, self.beta_did)
            for p in normal_prompts:
                with self.subTest(prompt=p):
                    recalled = memory.recall(db, self.beta, p)
                    self.assertEqual(recalled, [])
                    ctx = agent.context_for(p, ds, None, [])
                    self.assertNotIn("prior_workspaces_reference", ctx)

    def test_explicit_name_and_cross_session_phrase_recall_deterministic_summaries(self):
        with storage.connect() as db:
            by_name = memory.recall(db, self.beta, "Compare this with Alpha Sales")
            self.assertEqual(len(by_name), 1)
            card = by_name[0]
            self.assertEqual(card["workspace_name"], "Alpha Sales")
            rev_col = next(c for c in card["datasets"][0]["columns"] if c["name"] == "Revenue")
            self.assertEqual(rev_col["sum"], 300.0)
            self.assertEqual(rev_col["mean"], 150.0)
            self.assertEqual(rev_col["min"], 100)
            self.assertEqual(rev_col["max"], 200)
            self.assertEqual(card["artifacts"][0]["title"], "Alpha Revenue Split")
            self.assertEqual(card["artifacts"][0]["summary_table"]["rows"], [{"total_rev": 300}])
            # Never leak raw row arrays from other workspaces
            dumped = json.dumps(card)
            self.assertNotIn("North", dumped)
            self.assertNotIn("rows_json", dumped)

            by_phrase = memory.recall(db, self.beta, "How does volume compare across my previous workspaces?")
            self.assertTrue(any(c["workspace_name"] == "Alpha Sales" for c in by_phrase))

    def test_chat_api_explicit_reference_and_sessions_metadata(self):
        sessions = self.client.get("/api/sessions").json()
        alpha_meta = next(s for s in sessions if s["id"] == self.alpha)
        self.assertEqual(alpha_meta["dataset_name"], "alpha_sales.csv")
        self.assertEqual(alpha_meta["version_count"], 1)

        seen_payloads = []

        async def fake_complete(messages, _settings, adapter=agent.OUTPUT):
            seen_payloads.append(json.loads(messages[1]["content"]))
            return agent.Reply(type="markdown", markdown="Beta has 15 tickets vs Alpha Sales $300 revenue.")

        with patch.object(agent, "complete", new=AsyncMock(side_effect=fake_complete)):
            resp = self.client.post(
                f"/api/sessions/{self.beta}/chat",
                json={
                    "prompt": "How does this compare?",
                    "dataset_id": self.beta_did,
                    "reference_session_id": self.alpha,
                },
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["type"], "markdown")
        self.assertEqual(len(seen_payloads), 1)
        self.assertIn("prior_workspaces_reference", seen_payloads[0])
        self.assertEqual(seen_payloads[0]["prior_workspaces_reference"][0]["workspace_name"], "Alpha Sales")

        beta_ws = self.client.get(f"/api/sessions/{self.beta}").json()
        assistant_msg = [m for m in beta_ws["messages"] if m["role"] == "assistant"][-1]
        self.assertEqual(assistant_msg["references"], [{"id": self.alpha, "name": "Alpha Sales"}])

        # Verify ContextVar is reset cleanly after the request
        self.assertIsNone(memory.CURRENT_REFS.get())

        # Invalid or self reference returns 404
        bad = self.client.post(
            f"/api/sessions/{self.beta}/chat",
            json={"prompt": "Compare", "dataset_id": self.beta_did, "reference_session_id": self.beta},
        )
        self.assertEqual(bad.status_code, 404)


if __name__ == "__main__":
    unittest.main()
