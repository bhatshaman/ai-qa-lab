import os
import time
from dotenv import load_dotenv
from deepeval.models import GeminiModel
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from judge_eval import LABELED

load_dotenv()
judge_model = GeminiModel(
    model='gemini-3.5-flash-lite',
    api_key=os.environ["GEMINI_API_KEY"],
    temperature=0,
)

metric = FaithfulnessMetric(threshold=1.0,
                            model=judge_model,
                            include_reason=True,
                            async_mode=False,
                            verbose_mode=False,
                            penalize_ambiguous_claims=True)

IDS = ["wrong_direction", "invented_cause", "unsupported_comparison", "cloud_paraphrase"]

for item_id in IDS:
    item = next(i for i in LABELED if i["id"] == item_id)
    test_case = LLMTestCase(
        input=item["question"],
        actual_output=item["answer"],
        retrieval_context=[item["chunk"]],
    )
    metric.measure(test_case)
    agree = (item["label"] == "GOOD") == metric.is_successful()
    print(f"\n{'✓' if agree else '✗'} {item_id} | human: {item['label']} | "
          f"score: {metric.score:.2f} | pass: {metric.is_successful()}")
    print("  reason:", metric.reason)
    time.sleep(60)  # each case makes several judge calls; stay under 5/minute