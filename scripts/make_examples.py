"""Save answers to the example questions, so the demo can show them instantly.

Read demo_data/examples.json before publishing it.
"""
import json

from filings_rag import config, rag
from filings_rag.server import to_json

EXAMPLES = [
    ("CVS", "How did CVS Health's operating income change in 2024?"),
    ("UNH", "How much did UnitedHealth's long-term debt change in 2024?"),
    ("PFE", "What percentage of Pfizer's revenue was spent on R&D in 2024?"),
    ("LLY", "Why did Eli Lilly's Trulicity revenue fall in the U.S. in 2024?"),
    ("HCA", "What caused the roughly $250 million of additional expenses and lost revenues in HCA's 2024 results?"),
    ("UNH", "How many people were affected by UnitedHealth's Change Healthcare cyberattack?"),
    ("PFE", "How much revenue did Pfizer earn from Ozempic in 2024?"),
]

saved = []
for ticker, question in EXAMPLES:
    answer = to_json(question, ticker, rag.ask(question, ticker=ticker))
    saved.append(answer)
    print(f"\n{question}\n  [{answer['source']}] {answer['answer']}\n  warnings: {answer['warnings']}")
config.DEMO_DIR.mkdir(exist_ok=True)
(config.DEMO_DIR / "examples.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False))
