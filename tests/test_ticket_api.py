import unittest
import httpx
from eaep.api import app

class TestTicketAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        )
        self.payload = {
            "tenant_id": "t1",
            "ticket_id": "T-1",
            "text": "Cannot access account",
            "status": "open",
            "age_hours": 8,
            "retries": 3,
        }

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_review_required(self):
        response = await self.client.post("/tickets/review", json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "tenant_id": "t1", "ticket_id": "T-1", "requires_review": True,
        })

    async def test_closed(self):
        response = await self.client.post(
            "/tickets/review", json={**self.payload, "status": "closed"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["requires_review"])

    async def test_negative_retries(self):
        response = await self.client.post(
            "/tickets/review", json={**self.payload, "retries": -1}
        )
        self.assertEqual(response.status_code, 422)

    async def test_extra_field(self):
        response = await self.client.post(
            "/tickets/review", json={**self.payload, "unexpected": "field"}
        )
        self.assertEqual(response.status_code, 422)

    async def test_age_threshold(self):
        response = await self.client.post(
            "/tickets/review", json={**self.payload, "retries": 0, "age_hours": 24}
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["requires_review"])
