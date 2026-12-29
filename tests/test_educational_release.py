import unittest
from unittest.mock import Mock
from eaep.contracts import TicketInput
from eaep.optimization.release_demo import route_ticket

class EducationalReleaseTests(unittest.TestCase):
    def test_rejected_candidates_never_invoke_model(self):
        scorer = Mock(return_value="routine")
        ticket = TicketInput(tenant_id="t1", ticket_id="EDU-REVIEW", text="Synthetic support request",
                             status="open", age_hours=1, retries=0)
        report = {"active": None, "production_approved": False,
                  "candidates": {v: {"qualified": False, "reasons": ["heldout_accuracy_below_floor"]}
                                 for v in ("fp32", "int8")}}
        result = route_ticket(ticket, report, scorer)
        scorer.assert_not_called()
        self.assertEqual(result["source"], "manual_review")
        self.assertEqual(result["reason"], "no_qualified_local_model")
        self.assertIs(result["assessment"]["requires_review"], True)
        self.assertEqual(result["assessment"]["tenant_id"], ticket.tenant_id)
        self.assertEqual(result["assessment"]["ticket_id"], ticket.ticket_id)

if __name__ == "__main__":
    unittest.main()
