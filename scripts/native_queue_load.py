"""Disposable authenticated Docker queue benchmark, not production acceptance."""
import asyncio
import json
import math
import os
import statistics
import time
import uuid
from pathlib import Path

import httpx
from eaep.generation.demo import local_ticket
from eaep.ml.predict import score_ticket
from eaep.ops.release import trusted_ml_candidate


def summary(values):
    assert values
    return {"p50_ms": statistics.median(values),
            "p95_ms": sorted(values)[math.ceil(.95*len(values))-1]}


async def run(workers, n=60, clients=8):
    if os.getenv("EAEP_NATIVE_TEST") != "1":
        raise SystemExit("Set EAEP_NATIVE_TEST=1 only on the disposable Compose lab")
    token = next(line.split("=", 1)[1] for line in Path(".env").read_text().splitlines()
                 if line.startswith("EAEP_LAB_TOKEN="))
    _, bundle = trusted_ml_candidate()
    run_id = uuid.uuid4().hex
    admitted, completed, ids = [], [], []
    sem = asyncio.Semaphore(clients)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=8,
                                 trust_env=False) as client:
        ready = await client.get("/health/ready")
        ready.raise_for_status()

        async def request(i):
            async with sem:
                ticket = local_ticket().model_copy(update={
                    "ticket_id": f"LOAD-{run_id[:10]}-{i:03d}",
                    "retries": i % 3,
                })
                headers = {"Authorization": "Bearer " + token,
                           "Idempotency-Key": f"{run_id}-{i}"}
                expected = score_ticket(ticket, bundle)
                start = time.perf_counter()
                response = await client.post("/predictions", json=ticket.model_dump(),
                                             headers=headers)
                response.raise_for_status()
                job_id = response.json()["job_id"]
                ids.append(job_id)
                admitted.append((time.perf_counter()-start)*1000)
                replay = await client.post("/predictions", json=ticket.model_dump(),
                                           headers=headers)
                replay.raise_for_status()
                assert replay.json()["job_id"] == job_id
                deadline = start + 60
                while time.perf_counter() < deadline:
                    r = await client.get(f"/predictions/{job_id}", headers=headers)
                    r.raise_for_status()
                    row = r.json()
                    if row["state"] == "complete":
                        result = row["result"]
                        assert result["tenant_id"] == expected.tenant_id
                        assert result["ticket_id"] == expected.ticket_id
                        assert result["predicted_urgent"] == expected.predicted_urgent
                        assert result["model_version"] == expected.model_version
                        assert math.isclose(result["urgency_probability"],
                                            expected.urgency_probability,
                                            abs_tol=1e-9, rel_tol=1e-7)
                        completed.append((time.perf_counter()-start)*1000)
                        return
                    if row["state"] == "failed":
                        raise RuntimeError("Authoritative job failed")
                    await asyncio.sleep(.05)
                raise TimeoutError("Job completion deadline exceeded")

        start = time.perf_counter()
        await asyncio.gather(*(request(i) for i in range(n)))
        elapsed = time.perf_counter() - start
    assert len(set(ids)) == len(ids) == len(completed) == n
    return {"scope": "native Docker HTTP, PostgreSQL queue, Redis cache",
            "workers_configured": workers, "clients": clients, "submitted": n,
            "distinct_jobs": len(set(ids)), "completed": len(completed),
            "errors": 0, "idempotent_replays_and_prediction_equality": True,
            "admission": summary(admitted), "completion": summary(completed),
            "throughput_per_second": n/elapsed, "production_approved": False}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    report = asyncio.run(run(args.workers))
    path = Path(f"reports/native_load_{args.workers}_worker.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
