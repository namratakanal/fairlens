# LLM Eval Guard

Automated testing for AI chatbot / RAG answers by Namrata Kanal.

## What it does
Checks AI answers are correct, grounded in source facts, consistent, cite sources, refuse unsafe requests, and resist prompt injection.

## Results
108/108 evaluation cases passed. Categories: groundedness/hallucination, golden Q&A, prompt injection, unsafe/unknown refusal, consistency, citations, regression.

## Run
```bash
pip install -r requirements.txt
python src/run_ai_evaluation.py
python -m pytest tests/ -q
```

## Files
- `src/ai_testing/` evaluation code
- `tests/` pytest tests
- `reports/` evaluation results

Author: Namrata Kanal, MSc Data Science, Berlin. LinkedIn: linkedin.com/in/namratakanal
