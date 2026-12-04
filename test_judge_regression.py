import os
import pytest
from dotenv import load_dotenv
from deepeval.models import GeminiModel
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from judge_eval import LABELED

load_dotenv()
judge_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.environ["GEMINI_API_KEY"],
    temperature=0
)

CASES = [i for i in LABELED if i["id"] in ("wrong_direction",)]  # widen when quota allows

@pytest.mark.parametrize("item", CASES, ids=[i["id"] for i in CASES])
def test_judge_matches_human_labels(item):
    metric = FaithfulnessMetric(
        threshold = 1.0,
        model = judge_model,
        async_mode=False,
        penalize_ambiguous_claims=True
    )
    test_case = LLMTestCase(
        input = item['question'],
        actual_output=item['answer'],
        retrieval_context=[item['chunk']]
    )
    metric.measure(test_case)
    expected_pass = item['label'] == 'GOOD'
    assert metric.is_successful() == expected_pass, \
        f"Judge disagrees with human label: score={metric.score}, reason={metric.reason}"