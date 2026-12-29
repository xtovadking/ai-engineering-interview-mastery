import openai

from eaep.generation.contracts import ProviderResult
from eaep.generation.providers.base import ProviderFailure, classify_status, response_schema


class OpenAIProvider:
    name = "openai"

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def common(self, request):
        return {
            "model": self.model,
            "instructions": request.instructions,
            "input": request.input_text,
            "text": {"format": {
                "type": "json_schema", "name": "support_response",
                "schema": response_schema(), "strict": True
            }},
            "truncation": "disabled"
        }

    def _run(self, operation):
        try:
            return operation()
        except openai.APIStatusError as exc:
            raise ProviderFailure(self.name, classify_status(exc.status_code), exc.status_code) from exc
        except openai.APIConnectionError as exc:
            raise ProviderFailure(self.name, True) from exc

    def count_input(self, request, timeout):
        count = self._run(lambda: self.client.responses.input_tokens.count(
            **self.common(request), timeout=timeout
        ))
        return count.input_tokens

    def normalize(self, response):
        usage = response.usage
        metadata = {
            "provider": self.name, "model": response.model,
            "response_id": response.id,
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None
        }
        refusal = any(
            part.type == "refusal"
            for item in response.output if item.type == "message"
            for part in item.content
        )
        if refusal:
            return ProviderResult(status="refused", **metadata)
        if response.status != "completed" or not response.output_text:
            return ProviderResult(status="incomplete", **metadata)
        return ProviderResult(status="completed", text=response.output_text, **metadata)

    def generate(self, request, timeout):
        response = self._run(lambda: self.client.responses.create(
            **self.common(request), max_output_tokens=request.max_output_tokens,
            store=False, timeout=timeout
        ))
        return self.normalize(response)

    def generate_stream(self, request, timeout):
        # Buffer provider events; nothing provisional is released to a caller.
        def collect():
            with self.client.responses.create(
                **self.common(request), max_output_tokens=request.max_output_tokens,
                store=False, stream=True, timeout=timeout
            ) as stream:
                for event in stream:
                    if event.type in {"response.completed", "response.incomplete", "response.failed"}:
                        return self.normalize(event.response)
                    if event.type == "error":
                        # Unknown streaming failure: do not replay automatically.
                        raise ProviderFailure(self.name, False)
            return ProviderResult(status="incomplete", provider=self.name, model=self.model)
        return self._run(collect)
