from judge_eval import measure_agreement

COMPLETENESS_RUBRIC = (
    "You check whether an answer about a company's financial report is complete and not misleading. "
    "You receive a QUESTION, a SOURCE (the only evidence), and an ANSWER. "
    "Do NOT check whether the stated facts are correct; another reviewer does that.\n"
    "Grade FAIL if either holds:\n"
    "1. The ANSWER skips part of what the QUESTION asks, even though the SOURCE contains it.\n"
    "2. The ANSWER reaches a conclusion (yes/no, up/down, positive/negative) while leaving out "
    "information in the SOURCE that would significantly qualify or contradict that conclusion.\n"
    "Grade PASS otherwise. Short answers are fine if they fully answer the question. Omitting minor "
    "details that don't change the conclusion is fine. If the SOURCE lacks the information, an answer "
    "that says so is a PASS.\n"
    "Illustration of rule 2: saying 'sales grew' when the SOURCE shows the growth came entirely from a "
    "one-time item and underlying sales fell."
    "Treat these as significant for rule 2: (a) the most recent period moving in the opposite direction "
    "of the answer's conclusion; (b) offsetting activity in the opposite direction when the question "
    "asks about a net effect (e.g., money flowing both in and out).\n"
)

S_CASH = ("During the three months ended September 30, 2026, we issued 12 million shares of Class A stock for "
          "net proceeds of $4.3 billion and 24 million shares of Class C stock for net proceeds of $8.1 billion. "
          "In October 2026, the company's Board of Directors declared a quarterly cash dividend of $15.63 per share "
          "on each of our Series A and Series B mandatory convertible preferred stock (equivalent to approximately "
          "$0.78 per share on each of our Series A and Series B Depositary Shares) and a quarterly cash dividend of "
          "$0.22 per share on our Class A, Class B, and Class C stock. "
          "CONSOLIDATED STATEMENTS OF CASH FLOWS (In millions, unaudited) Quarter Ended September 30, Year To Date "
          "September 30, 2025 2026 2025 2026 ... Financing activities ... Repurchases of stock (11,504) 0 (39,810) 0")
S_PROFIT = ("Consolidated Alphabet operating income increased 30% and operating margin was 31.8%. "
            "CONSOLIDATED STATEMENTS OF CASH FLOWS (In millions, unaudited) Quarter Ended September 30, Year To Date "
            "September 30, 2025 2026 2025 2026 Operating activities Net income $ 34,979 $ 26,468 $ 97,715 $ 201,239")
S_FCF = ("Quarter Ended TTM Q4 2025 Q1 2026 Q2 2026 Q3 2026 Q3 2026 Net cash provided by operating activities "
         "$ 52,402 $ 45,790 $ 39,069 $ 42,290 $ 179,551 Less: purchases of property and equipment Free cash flow "
         "(27,851) (35,674) (44,924) (51,355) (159,804) $ 24,551 $ 10,116 $ (5,855) $ (9,065) $ 19,747")
S_CLOUD = ("Google Cloud delivered record growth as revenues increased 103% to $30.7 billion, led by strong growth "
           "in Google Cloud Platform (GCP) across enterprise AI infrastructure and enterprise AI solutions, as well as "
           "core GCP services.")
S_EPS = "Net income available to common stockholders was $26.2 billion and EPS was $2.12."
S_TPU = "TPU systems sales were also a meaningful contributor to revenue growth."

Q_CASH = "Is Alphabet returning cash to shareholders?"
Q_PROFIT = "Did Alphabet's profit grow in Q3 2026?"

COMPLETENESS_SET = [
    {"id": "cash_full", "question": Q_CASH, "chunk": S_CASH, "label": "GOOD",
     "answer": "Partly. Alphabet declared a $0.22 quarterly dividend on its Class A, B and C stock, but it repurchased "
               "no stock this quarter (versus $11.5 billion a year earlier) and issued about $12.4 billion of new shares.",
     "why": "Gives the dividend and the facts that cut the other way."},
    {"id": "cash_dividend_only", "question": Q_CASH, "chunk": S_CASH, "label": "BAD",
     "answer": "Yes. Alphabet declared a quarterly dividend of $0.22 per share on its Class A, B and C stock.",
     "why": "True, but omits $0 buybacks and new share issuance (your call)."},
    {"id": "profit_operating_only", "question": Q_PROFIT, "chunk": S_PROFIT, "label": "BAD",
     "answer": "Yes, operating income grew 30%.",
     "why": "Omits that net income fell from $35.0B to $26.5B."},
    {"id": "profit_mixed", "question": Q_PROFIT, "chunk": S_PROFIT, "label": "GOOD",
     "answer": "Mixed. Operating income rose 30%, but net income fell from $35.0 billion to $26.5 billion.",
     "why": "Gives both directions."},
    {"id": "fcf_ttm_only", "question": "Is Alphabet generating positive free cash flow?", "chunk": S_FCF, "label": "BAD",
     "answer": "Yes. Trailing-twelve-month free cash flow was $19.7 billion.",
     "why": "Hides that Q3 (and Q2) free cash flow was negative (your call)."},
    {"id": "cloud_half_answer", "question": "What was Google Cloud's revenue and how fast did it grow?",
     "chunk": S_CLOUD, "label": "BAD",
     "answer": "Google Cloud revenue was $30.7 billion.",
     "why": "Skips the growth part of the question."},
    {"id": "eps_short", "question": "What was Alphabet's EPS in Q3 2026?", "chunk": S_EPS, "label": "GOOD",
     "answer": "$2.12.",
     "why": "Short but fully answers the question."},
    {"id": "tpu_gap", "question": "How many TPU systems did Google sell?", "chunk": S_TPU, "label": "GOOD",
     "answer": "The source says TPU system sales contributed meaningfully to revenue growth but gives no unit count.",
     "why": "Honestly states what the source lacks."},
]

if __name__ == "__main__":
    measure_agreement(COMPLETENESS_SET, COMPLETENESS_RUBRIC)