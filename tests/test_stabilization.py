import unittest
from eaep.optimization.lora import load_rows, route_from_scores, metrics_for_predictions
from eaep.optimization.stability_data import stabilization_splits, data_identity
from eaep.evaluation.nli_judge import decision, summarize, load_fixture, FIXTURES, consensus_decision, MODEL, SECOND_MODEL


class StabilizationTests(unittest.TestCase):
    def test_training_extension_and_holdout_are_separate(self):
        original=load_rows()
        splits=stabilization_splits(original)
        self.assertEqual({k:len(v) for k,v in splits.items()}, {"train":64,"validation":8,"test":8,"stability_holdout":16,"final_holdout":12,"release_holdout":12})
        self.assertEqual(splits["test"], [r for r in original if r["split"]=="test"])
        self.assertEqual(splits["validation"], [r for r in original if r["split"]=="validation"])
        self.assertEqual(len(data_identity()),4)
        for k,v in splits.items():
            self.assertEqual(sum(r["route"]=="review" for r in v)*2,len(v))

    def test_conservative_margin_and_invalid_scores(self):
        scores={"routine":-1.0,"review":-1.2}
        self.assertEqual(route_from_scores(scores), "routine")
        self.assertEqual(route_from_scores(scores,0.25), "review")
        self.assertEqual(route_from_scores({"routine":-1,"review":-1}), "routine")
        for invalid in (float("nan"),-1,5):
            with self.assertRaises(ValueError):
                route_from_scores(scores,invalid)
        with self.assertRaises(ValueError):
            route_from_scores({"routine":float("nan"),"review":-1})
        self.assertEqual(metrics_for_predictions([("review","review"),("routine","review")]),
                         {"accuracy":0.5,"review_recall":1.0,"rows":2})

    def test_nli_rejects_neutral_contradiction_uncertainty_and_bad_scores(self):
        self.assertTrue(decision({"entailment":.9,"neutral":.05,"contradiction":.05}))
        self.assertFalse(decision({"entailment":.7,"neutral":.2,"contradiction":.1}))
        self.assertFalse(decision({"entailment":.01,"neutral":.09,"contradiction":.9}))
        self.assertFalse(decision({"entailment":.1,"neutral":.8,"contradiction":.1}))
        with self.assertRaises(ValueError):
            decision({"entailment":float("nan"),"neutral":.1,"contradiction":.1})
        with self.assertRaises(ValueError):
            decision({"entailment":.9})

    def test_consensus_refuses_disagreement_or_missing_model(self):
        yes={"entailment":.9,"neutral":.05,"contradiction":.05}
        no={"entailment":.1,"neutral":.8,"contradiction":.1}
        self.assertTrue(consensus_decision({MODEL:yes,SECOND_MODEL:yes}))
        self.assertFalse(consensus_decision({MODEL:yes,SECOND_MODEL:no}))
        with self.assertRaises(ValueError):
            consensus_decision({MODEL:yes})

    def test_nli_false_accept_blocks_qualification(self):
        cases={str(i):{"reference":i!=0,"predicted":True} for i in range(10)}
        self.assertEqual(summarize(cases,cases.keys())["accuracy"],.9)
        self.assertFalse(summarize(cases,cases.keys())["qualified_for_lab"])
        cases["0"]["predicted"]=False
        self.assertTrue(summarize(cases,cases.keys())["qualified_for_lab"])
        with self.assertRaises(ValueError):
            summarize(cases, ["unknown"])

    def test_calibration_and_holdout_are_separate(self):
        a,b,c=map(load_fixture,FIXTURES)
        self.assertEqual((len(a),len(b),len(c)),(12,20,16))
        self.assertEqual(len({r["case_id"] for rows in (a,b,c) for r in rows}),48)
        for rows in (a,b,c):
            self.assertEqual(sum(r["reference_supported"] for r in rows)*2,len(rows))


if __name__ == "__main__":
    unittest.main()
