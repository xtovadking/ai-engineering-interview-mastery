"""Isolated library integrations, scripted judge only, never live LLM evaluation."""
import unittest
class RagasProfile(unittest.IsolatedAsyncioTestCase):
    async def test_id_metrics_missing_and_extra(self):
        from eaep.evaluation.ragas_checks import id_scores
        scores=await id_scores({"retrieved_ids":["a","wrong"],"reference_ids":["a","b","c"]})
        self.assertAlmostEqual(scores["precision"],.5)
        self.assertAlmostEqual(scores["recall"],1/3)
class DeepEvalProfile(unittest.TestCase):
    def test_scripted_contradiction(self):
        from deepeval.models import DeepEvalBaseLLM
        from eaep.evaluation.deepeval_checks import evaluate_with_deepeval
        from eaep.evaluation.golden import load_golden
        class ScriptedJudge(DeepEvalBaseLLM):
            def __init__(self,row,verdict):
                self.row=row;self.verdict=verdict;self.calls=[]
                super().__init__("eaep-scripted-fixture")
            def load_model(self):return self
            def get_model_name(self):return "eaep-scripted-fixture"
            def generate(self,prompt,schema=None,**kwargs):
                self.calls.append(schema.__name__)
                if schema.__name__=="Truths":return schema(truths=self.row["retrieved_contexts"])
                if schema.__name__=="Claims":return schema(claims=[self.row["response"]])
                if schema.__name__=="Verdicts":return schema(verdicts=[{"verdict":self.verdict,"reason":"preassigned fixture verdict"}])
                raise AssertionError("Unexpected schema")
            async def a_generate(self,*args,**kwargs):return self.generate(*args,**kwargs)
        rows={r["case_id"]:r for r in load_golden()}
        for id_,verdict,score in [("g01","yes",1.0),("g04","no",0.0)]:
            j=ScriptedJudge(rows[id_],verdict)
            self.assertEqual(evaluate_with_deepeval(rows[id_],j),score)
            self.assertEqual(j.calls,["Truths","Claims","Verdicts"])
