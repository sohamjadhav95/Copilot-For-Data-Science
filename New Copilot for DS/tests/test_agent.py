import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from backend import agent


class ProviderChecks(unittest.IsolatedAsyncioTestCase):
    settings = {"key": "test", "model": "fixture", "base": "http://fixture.local/v1"}

    async def simulate(self, responses):
        remaining = iter(responses)
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: next(remaining)))
        with patch.object(agent.httpx, "AsyncClient", return_value=client), patch.object(agent.asyncio, "sleep", new_callable=AsyncMock) as delay:
            reply = await agent.complete([], self.settings)
            return reply, delay.await_count

    async def test_short_rate_limit_recovers_once(self):
        body = {"choices": [{"message": {"content": json.dumps({"type": "markdown", "markdown": "Recovered."})}, "finish_reason": "stop"}]}
        answer, waits = await self.simulate([httpx.Response(429, headers={"retry-after": "1"}), httpx.Response(200, json=body)])
        self.assertEqual(answer.markdown, "Recovered.")
        self.assertEqual(waits, 1)

    async def test_long_rate_limit_is_actionable(self):
        with self.assertRaisesRegex(agent.ProviderError, "120 seconds"):
            await self.simulate([httpx.Response(429,headers={"retry-after": "120"})])

    async def test_repeated_throttle_is_bounded(self):
        with self.assertRaises(agent.ProviderError) as result:
            await self.simulate([httpx.Response(429,headers={"retry-after":"0"}) for _ in range(2)])
        self.assertEqual(result.exception.status,429)

    async def test_incomplete_generation_is_rejected(self):
        with self.assertRaisesRegex(agent.ProviderError,"incomplete"):
            await self.simulate([httpx.Response(200,json={"choices":[{"finish_reason":"length","message":{"content":"{"}}]})])

    def test_unrelated_prompt_skips_history(self):
        previous = {"title":"Regional sales","code":'{"html":"<p>Sales</p>"}',"version":1}
        history = [{"role":"assistant","body":"Sales were 123"}]
        context = agent.context_for("What is a histogram?",None,previous,history)
        self.assertEqual(context,{"current_request":"What is a histogram?"})
        followup = agent.context_for("Add monthly revenue to this dashboard.",None,previous,history)
        self.assertIn("code",followup["selected_output"])
        self.assertTrue(followup["recent_conversation"])
        clarify = agent.context_for("I mean which country uses what payment?",None,previous,history)
        self.assertTrue(clarify["recent_conversation"])

    async def test_respond_self_heals_schema_and_data_errors(self):
        d = {
            "name": "orders.csv",
            "version": 1,
            "row_count": 2,
            "columns_json": json.dumps(["Country", "Payment_Method", "Revenue"]),
            "rows_json": json.dumps([["India", "UPI", 100], ["USA", "Card", 200]]),
            "profile_json": json.dumps([
                {"name": "Country", "type": "text", "missing": 0},
                {"name": "Payment_Method", "type": "text", "missing": 0},
                {"name": "Revenue", "type": "number", "missing": 0, "min": 100, "max": 200},
            ]),
        }
        bad_query = agent.Queries(type="calculate", queries=[agent.Calculation(operation="sum", column="Nonexistent")])
        good_query = agent.Queries(type="calculate", queries=[agent.Calculation(operation="sum", column="Revenue", group_by=["Country", "Payment_Method"])])
        good_reply = agent.Reply(type="markdown", markdown="Aligned answer using Revenue.")
        with patch.object(agent, "_effective_settings", return_value=self.settings), patch.object(
            agent, "complete", new=AsyncMock(side_effect=[agent.SchemaError("bad shape"), good_query, good_reply])
        ) as mock_complete:
            out = await agent.respond("which country use what payment and how much", d, None, [])
        self.assertEqual(out.markdown, "Aligned answer using Revenue.")
        self.assertEqual(mock_complete.await_count, 3)
        with patch.object(agent, "_effective_settings", return_value=self.settings), patch.object(
            agent, "complete", new=AsyncMock(side_effect=[bad_query, good_query, good_reply])
        ) as mock_complete:
            out2 = await agent.respond("which country use what payment and how much", d, None, [])
        self.assertEqual(out2.markdown, "Aligned answer using Revenue.")
        self.assertEqual(mock_complete.await_count, 3)

    async def test_build_page_falls_back_to_aligned_reply_on_persistent_sql_error(self):
        d = {
            "name": "orders.csv",
            "version": 1,
            "row_count": 1,
            "columns_json": json.dumps(["Country", "Revenue"]),
            "rows_json": json.dumps([["India", 100]]),
            "profile_json": json.dumps([
                {"name": "Country", "type": "text", "missing": 0},
                {"name": "Revenue", "type": "number", "missing": 0, "min": 100, "max": 100},
            ]),
        }
        bad_plan = agent.analysis.AnalysisPlan(
            title="Bad", design="test", queries=[agent.analysis.Query(name="summary", sql="SELECT MissingCol FROM data")]
        )
        fallback = agent.Reply(type="markdown", markdown="MissingCol is not in orders.csv; available columns are Country and Revenue.")
        with patch.object(agent, "_effective_settings", return_value=self.settings), patch.object(
            agent, "complete", new=AsyncMock(side_effect=[bad_plan, bad_plan, bad_plan, fallback])
        ) as mock_complete:
            out = await agent.respond("Show a chart of MissingCol by Country", d, None, [])
        self.assertIsInstance(out, agent.Reply)
        self.assertIn("Country and Revenue", out.markdown)
        self.assertEqual(mock_complete.await_count, 4)
