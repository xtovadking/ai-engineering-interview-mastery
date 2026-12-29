from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase


def evaluate_with_deepeval(row, judge_model):
    test_case = LLMTestCase(
        input=row["question"],
        actual_output=row["response"],
        retrieval_context=row["retrieved_contexts"],
    )

    metric = FaithfulnessMetric(
        model=judge_model,
        threshold=0.8,
        async_mode=False,
        include_reason=False,
    )

    metric.measure(test_case)
    return metric.score
