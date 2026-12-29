import sqlite3
import unittest
from pathlib import Path
from challenges.python.ticket_processing import latest_ticket_events

SQL = Path(__file__).resolve().parents[2] / "challenges/sql"

class TestLatestTicketEvents(unittest.TestCase):
    def test_out_of_order_and_tenants(self):
        events = [
            {"tenant_id": "t1", "ticket_id": "T-1", "event_seq": 3, "status": "closed"},
            {"tenant_id": "t2", "ticket_id": "T-1", "event_seq": 1, "status": "open"},
            {"tenant_id": "t1", "ticket_id": "T-1", "event_seq": 1, "status": "open"},
        ]
        result = latest_ticket_events(iter(events))
        self.assertEqual(result[("t1", "T-1")]["status"], "closed")
        self.assertEqual(result[("t2", "T-1")]["status"], "open")
    def test_empty(self):
        self.assertEqual(latest_ticket_events([]), {})

class TestActiveTicketSQL(unittest.TestCase):
    def test_counts_including_zero(self):
        with sqlite3.connect(":memory:") as conn:
            conn.executescript((SQL / "ticket_fixture.sql").read_text())
            rows = conn.execute((SQL / "active_ticket_counts.sql").read_text()).fetchall()
            self.assertEqual(rows, [("t1", 2), ("t2", 0), ("t3", 0)])
