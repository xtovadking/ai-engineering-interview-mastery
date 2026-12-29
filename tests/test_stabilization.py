import unittest
from eaep.optimization.lora import load_rows
from eaep.optimization.stability_data import stabilization_splits, data_identity
from eaep.evaluation.nli_judge import decision, summarize, load_fixture, FIXTURES


class StabilizationTests(unittest.TestCase):
    def test_training_extension_and_holdout_are_separate(self):
        original=load_rows()
        splits=stabilization_splits(original)
        self.assertEqual({k:len(v) for k,v in splits.items()}, {"train":64,"validation":8,"test":8,"stability_holdout":16})
        self.assertEqual(splits["test"], [r for r in original if r["split"]=="test"])
        self.assertEqual(splits["validation"], [r for r in original if r["split"]=="validation"])
        self.assertEqual(len(data_identity()),2)
        for k,v in splits.items():
            self.assertEqual(sum(r["route"]=="review" for r in v)*2,len(v))

    def test_nli_rejects_neutral_contradiction_uncertainty_and_bad_scores(self):
        self.assertTrue(decision({"entailment":.9,"neutral":.05,"contradiction":.05}))
        self.assertFalse(decision({"entailment":.7,"neutral":.2,"contradiction":.1}))
        self.assertFalse(decision({"entailment":.01,"neutral":.09,"contradiction":.9}))
        self.assertFalse(decision({"entailment":.1,"neutral":.8,"contradiction":.1}))
        with self.assertRaises(ValueError):
            decision({"entailment":float("nan"),"neutral":.1,"contradiction":.1})
        with self.assertRaises(ValueError):
            decision({"entailment":.9})

    def test_nli_false_accept_blocks_qualification(self):
        cases={str(i):{"reference":i!=0,"predicted":True} for i in range(10)}
        self.assertEqual(summarize(cases,cases.keys())["accuracy"],.9)
        self.assertFalse(summarize(cases,cases.keys())["qualified_for_lab"])
        cases["0"]["predicted"]=False
        self.assertTrue(summarize(cases,cases.keys())["qualified_for_lab"])
        with self.assertRaises(ValueError):
            summarize(cases, ["unknown"])

    def test_calibration_and_holdout_are_separate(self):
        a,b=map(load_fixture,FIXTURES)
        self.assertEqual((len(a),len(b)),(12,20))
        self.assertFalse({r["case_id"] for r in a}&{r["case_id"] for r in b})
        for rows in (a,b):
            self.assertEqual(sum(r["reference_supported"] for r in rows)*2,len(rows))


if __name__ == "__main__":
    unittest.main()
