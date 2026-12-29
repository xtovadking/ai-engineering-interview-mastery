import sqlite3
import unittest
import numpy as np
from pydantic import ValidationError
from mock.solutions import (
    rolling_alerts, SQL, masked_softmax, citation_gate,
    TicketStatusArgs, authorize_status,
)


class MockSolutionTests(unittest.TestCase):
    def test_rolling_threshold(self):
        events = [(0,"A"),(10,"A"),(15,"B"),(20,"A"),
                  (21,"A"),(80,"A"),(81,"A"),(82,"A")]
        self.assertEqual(rolling_alerts(events), [(20,"A"),(82,"A")])

    def test_rolling_order(self):
        with self.assertRaises(ValueError):
            rolling_alerts([(2,"A"),(1,"A")])

    def test_sql_scope_and_order(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE predictions (ticket_id TEXT, team_id TEXT, "
                       "urgency_probability REAL, tenant_id TEXT, model_version TEXT)")
            db.executemany("INSERT INTO predictions VALUES (?,?,?,?,?)", [
                ("T1","A",.8,"t1","v1"),("T2","A",.9,"t1","v1"),
                ("T3","A",.8,"t1","v1"),("T4","B",.7,"t1","v1"),
                ("T5","B",.3,"t1","v1"),("X","A",.99,"t2","v1"),
                ("Y","A",.98,"t1","v2")])
            rows=db.execute(SQL, {"tenant":"t1","version":"v1","threshold":.4}).fetchall()
            self.assertEqual([r[0] for r in rows],["T2","T1","T4"])

    def test_masked_softmax(self):
        out=masked_softmax([[1000,1000,1001],[1,2,3]],
                           [[True,True,False],[False,False,False]])
        np.testing.assert_allclose(out, [[.5,.5,0],[0,0,0]])

    def test_masked_invalid(self):
        with self.assertRaises(ValueError):
            masked_softmax([[np.nan]], [[True]])

    def test_citations(self):
        self.assertTrue(citation_gate(["a"], {"a","b"}))
        self.assertFalse(citation_gate([], {"a","b"}))
        self.assertFalse(citation_gate(["foreign"], {"a","b"}))

    def test_status_scope(self):
        args = TicketStatusArgs(ticket_id="T1")
        self.assertEqual(authorize_status(args,"t1",{("t1","T1")}),("t1","T1"))
        with self.assertRaises(PermissionError):
            authorize_status(args,"t2",{("t1","T1")})
        with self.assertRaises(ValidationError):
            TicketStatusArgs(ticket_id="T1", tenant_id="t2")
