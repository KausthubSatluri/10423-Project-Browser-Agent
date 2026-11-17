import unittest
from types import SimpleNamespace

from agentlab.llm import tracking

from browser_agents.deepseek_backend import DeepSeekChatModel


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=25,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
        )
        return SimpleNamespace(
            id="response-1",
            model="deepseek-flash-versioned",
            system_fingerprint="fp",
            usage=usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content="<action>noop()</action>"))],
        )


class FakeClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.chat = SimpleNamespace(completions=FakeCompletions())


class BackendTests(unittest.TestCase):
    def test_mocked_response_and_cost(self):
        model = DeepSeekChatModel(
            model_name="deepseek-flash",
            base_url="https://api.deepseek.com",
            api_key="secret",
            client_factory=FakeClient,
            input_price_per_million=1.0,
            cached_input_price_per_million=0.1,
            output_price_per_million=2.0,
        )
        with tracking.set_tracker() as tracker:
            answer = model([{"role": "user", "content": "test"}])
        self.assertEqual(answer["content"], "<action>noop()</action>")
        kwargs = model.client.chat.completions.kwargs
        self.assertEqual(kwargs["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(kwargs["max_tokens"], 2048)
        self.assertFalse(kwargs["stream"])
        expected = 60 / 1_000_000 + 40 * 0.1 / 1_000_000 + 25 * 2 / 1_000_000
        self.assertAlmostEqual(tracker.cost, expected)
        self.assertEqual(model.get_stats()["api_cached_input_tokens"], 40)


if __name__ == "__main__":
    unittest.main()

