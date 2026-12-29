import json
import unittest
from unittest.mock import patch
from importlib.util import find_spec

from challenges.generation_examples import example_request, example_completed_response
from eaep.generation.contracts import ProviderResult
from eaep.generation.providers.base import ProviderFailure
from eaep.generation.routing import Route, generate_with_fallback
from eaep.generation.validation import validate_response

SDK_AVAILABLE = all(find_spec(pkg) is not None for pkg in ("openai", "anthropic", "httpx2"))
if SDK_AVAILABLE:
    import httpx2
    import openai
    import anthropic
    from eaep.generation.providers.openai import OpenAIProvider
    from eaep.generation.providers.anthropic import AnthropicProvider


def openai_response(text, status="completed", refusal=False):
    block = {"type": "refusal", "refusal": "fixture refusal"} if refusal else {
        "type": "output_text", "text": text, "annotations": []
    }
    return {
        "id": "resp_fixture", "object": "response", "created_at": 0,
        "model": "fixture-openai", "status": status,
        "output": [{"type": "message", "id": "msg_fixture", "status": "completed",
                    "role": "assistant", "content": [block]}],
        "usage": {"input_tokens": 180, "output_tokens": 70, "total_tokens": 250}
    }


def anthropic_response(text, stop_reason="end_turn"):
    return {
        "id": "msg_fixture", "type": "message", "role": "assistant",
        "model": "fixture-anthropic", "stop_reason": stop_reason, "stop_sequence": None,
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 180, "output_tokens": 70,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    }


def sse(events):
    return "".join(
        f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in events
    )


@unittest.skipUnless(SDK_AVAILABLE, "Install provider profile")
class TestProviderSDKs(unittest.TestCase):
    def setUp(self):
        self.request = example_request()
        self.text = example_completed_response().text
        self.calls = []

    def openai_client(self, handler):
        client = openai.OpenAI(
            api_key="fixture-only", max_retries=0, timeout=2,
            http_client=httpx2.Client(
                trust_env=False, transport=httpx2.MockTransport(handler)
            )
        )
        self.addCleanup(client.close)
        return OpenAIProvider(client, "fixture-openai")

    def anthropic_client(self, handler):
        client = anthropic.Anthropic(
            api_key="fixture-only", max_retries=0, timeout=2,
            http_client=httpx2.Client(
                trust_env=False, transport=httpx2.MockTransport(handler)
            )
        )
        self.addCleanup(client.close)
        return AnthropicProvider(client, "fixture-anthropic")

    def test_openai_sdk_generate_and_count(self):
        def handler(r):
            body = json.loads(r.content)
            self.calls.append((r.url.path, body))
            self.assertEqual(body["instructions"], self.request.instructions)
            self.assertEqual(body["input"], self.request.input_text)
            self.assertTrue(body["text"]["format"]["strict"])
            if r.url.path.endswith("/input_tokens"):
                return httpx2.Response(200, json={"object":"response.input_tokens","input_tokens":180})
            self.assertEqual(body["max_output_tokens"], 300)
            self.assertFalse(body["store"])
            return httpx2.Response(200, json=openai_response(self.text))
        provider = self.openai_client(handler)
        self.assertEqual(provider.count_input(self.request, 2), 180)
        result = provider.generate(self.request, 2)
        self.assertEqual(result.input_tokens, 180)
        self.assertEqual(result.output_tokens, 70)
        self.assertEqual(validate_response(result, self.request).status, "draft")
        self.assertEqual(len(self.calls), 2)

    def test_anthropic_sdk_generate_and_count(self):
        def handler(r):
            body = json.loads(r.content)
            self.calls.append((r.url.path, body))
            self.assertEqual(body["system"], self.request.instructions)
            self.assertEqual(body["messages"][0]["content"], self.request.input_text)
            self.assertEqual(body["output_config"]["format"]["type"], "json_schema")
            if r.url.path.endswith("/count_tokens"):
                return httpx2.Response(200, json={"input_tokens":180})
            self.assertEqual(body["max_tokens"], 300)
            return httpx2.Response(200, json=anthropic_response(self.text))
        provider = self.anthropic_client(handler)
        self.assertEqual(provider.count_input(self.request, 2), 180)
        result = provider.generate(self.request, 2)
        self.assertEqual(result.input_tokens, 180)
        self.assertEqual(result.output_tokens, 70)
        self.assertEqual(validate_response(result, self.request).status, "draft")
        self.assertEqual(len(self.calls), 2)

    def test_refusal_and_incomplete(self):
        for data, status in [
            (openai_response("", refusal=True), "refused"),
            (openai_response(self.text, status="incomplete"), "incomplete")
        ]:
            provider = self.openai_client(lambda r: httpx2.Response(200, json=data))
            self.assertEqual(provider.generate(self.request, 2).status, status)
        for stop, expected in [("refusal","refused"),("max_tokens","incomplete")]:
            provider = self.anthropic_client(lambda r: httpx2.Response(
                200, json=anthropic_response(self.text, stop)
            ))
            self.assertEqual(provider.generate(self.request, 2).status, expected)

    def test_transient_and_permanent_http_errors(self):
        for code, retryable in [(429, True), (403, False)]:
            for factory in (self.openai_client, self.anthropic_client):
                provider = factory(lambda r: httpx2.Response(
                    code, json={"error":{"type":"rate_limit_error","message":"fixture"}}
                ))
                with self.assertRaises(ProviderFailure) as ctx:
                    provider.generate(self.request, 2)
                self.assertEqual(ctx.exception.retryable, retryable)

    def test_openai_stream(self):
        events = [
            {"type":"response.output_text.delta","item_id":"msg_fixture","output_index":0,
             "content_index":0,"delta":self.text,"sequence_number":0},
            {"type":"response.completed","response":openai_response(self.text),"sequence_number":1}
        ]
        provider = self.openai_client(lambda r: httpx2.Response(
            200, headers={"content-type":"text/event-stream"}, text=sse(events)
        ))
        self.assertEqual(validate_response(
            provider.generate_stream(self.request, 2), self.request
        ).status, "draft")
        unfinished = self.openai_client(lambda r: httpx2.Response(
            200, headers={"content-type":"text/event-stream"}, text=sse(events[:1])
        ))
        self.assertEqual(unfinished.generate_stream(self.request, 2).status, "incomplete")

    def test_anthropic_stream(self):
        initial = anthropic_response("")
        initial.update(content=[], stop_reason=None, usage={"input_tokens":180,"output_tokens":0})
        events = [
            {"type":"message_start","message":initial},
            {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}},
            {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":self.text}},
            {"type":"content_block_stop","index":0},
            {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":None},
             "usage":{"output_tokens":70}},
            {"type":"message_stop"}
        ]
        provider = self.anthropic_client(lambda r: httpx2.Response(
            200, headers={"content-type":"text/event-stream"}, text=sse(events)
        ))
        self.assertEqual(validate_response(
            provider.generate_stream(self.request, 2), self.request
        ).status, "draft")
        unfinished = self.anthropic_client(lambda r: httpx2.Response(
            200, headers={"content-type":"text/event-stream"}, text=sse(events[:-1])
        ))
        self.assertEqual(unfinished.generate_stream(self.request, 2).status, "incomplete")


class FakeProvider:
    def __init__(self, name, outcome, count=180):
        self.name = name
        self.model = "fixture"
        self.outcome = outcome
        self.count = count
        self.calls = 0

    def count_input(self, request, timeout):
        return self.count

    def generate(self, request, timeout):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    generate_stream = generate


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.request = example_request()
        self.success = example_completed_response()

    def route(self, provider):
        return Route(provider, 1000, 400)

    def test_bounded_fallback_and_reservation(self):
        first = FakeProvider("first", ProviderFailure("first", True, 503))
        second = FakeProvider("second", self.success)
        routes = [self.route(first), self.route(second)]
        result = generate_with_fallback(self.request, routes, token_budget=960, deadline_seconds=5)
        self.assertEqual(result.status, "completed")
        self.assertEqual((first.calls,second.calls), (1,1))
        with self.assertRaises(RuntimeError):
            generate_with_fallback(self.request, routes, token_budget=959, deadline_seconds=5)
        self.assertEqual((first.calls,second.calls), (2,1))

    def test_nonretryable_and_refusal(self):
        second = FakeProvider("second", self.success)
        for outcome in [ProviderFailure("first", False, 403),
                        ProviderResult(status="refused"), ProviderResult(status="incomplete")]:
            routes = [self.route(FakeProvider("first", outcome)), self.route(second)]
            if isinstance(outcome, ProviderFailure):
                with self.assertRaises(ProviderFailure):
                    generate_with_fallback(self.request, routes, token_budget=960, deadline_seconds=5)
            else:
                self.assertEqual(generate_with_fallback(
                    self.request, routes, token_budget=960, deadline_seconds=5
                ).status, outcome.status)
        self.assertEqual(second.calls, 0)

    def test_deadline_and_output_cap(self):
        provider = FakeProvider("first", self.success)
        with patch("eaep.generation.routing.monotonic", side_effect=[0, 0, 6]):
            with self.assertRaises(TimeoutError):
                generate_with_fallback(self.request, [self.route(provider)],
                                       token_budget=1000, deadline_seconds=5)
        self.assertEqual(provider.calls, 0)
        with self.assertRaises(RuntimeError):
            generate_with_fallback(self.request, [Route(provider, 1000, 200)],
                                   token_budget=1000, deadline_seconds=5)
        self.assertEqual(provider.calls, 0)

    def test_context_cap(self):
        provider = FakeProvider("first", self.success, count=800)
        with self.assertRaises(RuntimeError):
            generate_with_fallback(self.request, [self.route(provider)],
                                   token_budget=2000, deadline_seconds=5)
        self.assertEqual(provider.calls, 0)


if __name__ == "__main__":
    unittest.main()
