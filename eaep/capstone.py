"""CPU-only acceptance profile for the synthetic EAEP support ticket."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from secrets import compare_digest
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict

from eaep.generation.demo import local_ticket
from eaep.generation.routing import Route
from eaep.ml.predict import score_ticket
from eaep.rag.fixture import load_fixture_release, reviewed_rag_gate, support_fixture
from eaep.rag.pipeline import AuthorizedScope, run_rag


class FixtureEncoder:
    model_id = "capstone-fixture-encoder-v1"

    def encode(self, texts):
        return np.asarray([[1., 0.] for _ in texts], dtype=np.float32)


from eaep.agents.contracts import TicketView

def load_candidate():
    report = json.loads(Path("reports/ml_baseline.json").read_text())
    artifact = Path("artifacts/ml/ticket-urgency-v1.candidate.joblib")
    if sha256(artifact.read_bytes()).hexdigest() != report["artifact_sha256"]:
        raise ValueError("Candidate checksum mismatch")
    for name, required in report["dependencies"].items():
        if version(name) != required:
            raise ValueError(f"Incompatible {name}")
    # This file and report must be obtained from the trusted release owner.
    # A checksum is not authentication. Never load untrusted joblib files.
    bundle = joblib.load(artifact)
    if (bundle["model_version"] != report["model_version"]
            or bundle["features"] != report["features"]
            or bundle["threshold"] != report["threshold"]):
        raise ValueError("Candidate contract mismatch")
    return bundle


def create_app(*, encoder=None, provider_factory=support_fixture):
    token = os.environ.get("EAEP_LAB_TOKEN", "")
    if len(token) < 32 or not token.isascii():
        raise RuntimeError("Set an ASCII lab token of at least 32 characters")
    ticket = local_ticket()
    scope = AuthorizedScope(ticket.tenant_id, ticket.ticket_id,
                            frozenset({"policy-01"}))
    release = load_fixture_release(FixtureEncoder.model_id)
    embedder = encoder if encoder is not None else FixtureEncoder()
    bundle = load_candidate()
    app = FastAPI(title="EAEP synthetic acceptance profile")

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if embedder.model_id != release.model_id:
            raise HTTPException(503, "Incompatible retrieval release")
        return {"status": "ready"}

    @app.post("/v1/support/{ticket_id}")
    def support(ticket_id: str, x_eaep_lab_token: str = Header(default="")):
        if not compare_digest(x_eaep_lab_token.encode(), token.encode()):
            raise HTTPException(401, "Authentication required")
        if ticket_id != scope.ticket_id:
            raise HTTPException(404, "Ticket not found")
        prediction = score_ticket(ticket, bundle)
        provider = provider_factory()
        result = run_rag(
            ticket, scope, release, embedder,
            [Route(provider, 1000, 400)], verify_draft=reviewed_rag_gate
        )
        # Local read-only tool contract; not an MCP network transport.
        view = TicketView(ticket_id=ticket.ticket_id, status=ticket.status,
                          retries=ticket.retries)
        return {
            "prediction": prediction,
            "ticket_status": view,
            "retrieval": result.retrieval,
            "generation": result.generation,
            "provider_count_calls": provider.count_calls,
            "provider_generation_calls": provider.calls,
            "production_approved": False,
        }

    return app
