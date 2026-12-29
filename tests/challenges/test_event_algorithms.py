import unittest
from challenges.python.event_algorithms import deduplicate_events, top_k_categories

class TestDeduplicateEvents(unittest.TestCase):
    def test_tenant_scoped_first_seen(self):
        events = [("t1", "e1"), ("t2", "e1"), ("t1", "e1"), ("t1", "e2")]
        self.assertEqual(deduplicate_events(events), [("t1", "e1"), ("t2", "e1"), ("t1", "e2")])
    def test_empty(self):
        self.assertEqual(deduplicate_events([]), [])

class TestTopKCategories(unittest.TestCase):
    def test_counts_ties(self):
        categories = ["billing", "access", "billing", "technical", "access"]
        self.assertEqual(top_k_categories(categories, 2), [("access", 2), ("billing", 2)])
    def test_bounds(self):
        self.assertEqual(top_k_categories([], 3), [])
        self.assertEqual(top_k_categories(["access"], 0), [])
        self.assertEqual(top_k_categories(["access"], 9), [("access", 1)])
    def test_negative(self):
        with self.assertRaises(ValueError):
            top_k_categories(["access"], -1)
