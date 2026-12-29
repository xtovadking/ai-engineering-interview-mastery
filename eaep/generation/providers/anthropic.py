import anthropic

from eaep.generation.contracts import ProviderResult
from eaep.generation.providers.base import ProviderFailure, classify_status, response_schema


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def common(self, request):
        return {
            "model": self.model,
            "system": request.instructions,
            "messages": [{"role": "user", "content": request.input_text}],
            "output_config": {"format": {
                "type": "json_schema", "schema": response_schema()
            }}
        }

    def _run(self, operation):
        try:
            return operation()
        except anthropic.APIStatusError as exc:
            raise ProviderFailure(self.name, classify_status(exc.status_code), exc.status_code) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderFailure(self.name, True) from exc

    def count_input(self, request, timeout):
        count = self._run(lambda: self.client.messages.count_tokens(
            **self.common(request), timeout=timeout
        ))
        return count.input_tokens

    def normalize(self, message):
        metadata = {
            "provider": self.name, "model": message.model,
            "response_id": message.id,
            "input_tokens": (message.usage.input_tokens
                             + (message.usage.cache_creation_input_tokens or 0)
                             + (message.usage.cache_read_input_tokens or 0)),
            "output_tokens": message.usage.output_tokens
        }
        if message.stop_reason == "refusal":
            return ProviderResult(status="refused", **metadata)
        text = "".join(block.text for block in message.content if block.type == "text")
        if message.stop_reason != "end_turn" or not text:
            return ProviderResult(status="incomplete", **metadata)
        return ProviderResult(status="completed", text=text, **metadata)

    def generate(self, request, timeout):
        message = self._run(lambda: self.client.messages.create(
            **self.common(request), max_tokens=request.max_output_tokens, timeout=timeout
        ))
        return self.normalize(message)

    def generate_stream(self, request, timeout):
        def collect():
            ended = False
            with self.client.messages.stream(
                **self.common(request), max_tokens=request.max_output_tokens, timeout=timeout
            ) as stream:
                for event in stream:
                    if event.type == "message_stop":
                        ended = True
                if ended:
                    return self.normalize(stream.get_final_message())
            return ProviderResult(status="incomplete", provider=self.name, model=self.model)
        return self._run(collect)
