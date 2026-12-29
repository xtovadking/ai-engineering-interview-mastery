from eaep.evaluation.golden import load_golden
async def id_scores(row):
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextRecall,IDBasedContextPrecision
    sample=SingleTurnSample(retrieved_context_ids=row["retrieved_ids"],reference_context_ids=row["reference_ids"])
    return {"recall":await IDBasedContextRecall().single_turn_ascore(sample),"precision":await IDBasedContextPrecision().single_turn_ascore(sample)}
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


async def evaluate_faithfulness(row, judge_model):
    async with AsyncOpenAI() as client:
        judge = llm_factory(judge_model, client=client)

        metric = Faithfulness(llm=judge)

        result = await metric.ascore(
            user_input=row["question"],
            response=row["response"],
            retrieved_contexts=row["retrieved_contexts"],
        )

        return result.value

if __name__=="__main__":
    import asyncio
    print(asyncio.run(id_scores(load_golden()[0])))
