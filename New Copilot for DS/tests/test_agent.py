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
