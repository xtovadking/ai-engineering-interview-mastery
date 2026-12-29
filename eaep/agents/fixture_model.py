"""Deterministic model adapter that exercises the real SDK runner offline."""
import json
from agents import Model, ModelResponse, Usage
from openai.types.responses import (
    ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
)


def tool_call(name, args, call_id):
    return ResponseFunctionToolCall(type="function_call", name=name,
                                    arguments=json.dumps(args), call_id=call_id,
                                    id=f"fc_{call_id}", status="completed")


def decision(ticket_id, observed_status=None, proposal_id=None):
    body = json.dumps(dict(ticket_id=ticket_id, disposition="review_required",
                           observed_status=observed_status, proposal_id=proposal_id))
    return ResponseOutputMessage(
        id="msg_fixture", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=body, annotations=[])]
    )


class ScriptedModel(Model):
    def __init__(self, turns, repeat=False):
        self.turns = list(turns)
        self.repeat = repeat
        self.calls = 0
        self.inputs = []

    async def get_response(self, system_instructions, input, model_settings,
                           tools, output_schema, handoffs, tracing, *,
                           previous_response_id=None, conversation_id=None,
                           prompt=None):
        self.inputs.append(input)
        index = self.calls
        self.calls += 1
        if index >= len(self.turns):
            if not self.repeat:
                raise RuntimeError("Scripted response exhausted")
            index = len(self.turns)-1
        return ModelResponse(output=self.turns[index], usage=Usage(requests=1),
                             response_id=None)

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError("Streaming not used by fixture")
        if False:
            yield None
