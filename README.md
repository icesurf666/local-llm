# Text Intelligence LLM Pipeline

A small Python CLI that turns raw user text into a validated JSON result. It
extracts meaning, classifies the request, routes it to a category-specific
response strategy, generates a final answer, and checks that answer against the
source text.

The project works with OpenAI and OpenAI-compatible providers such as
OpenRouter.

## What it does

- Extracts a summary, key points, and important details.
- Classifies the request as `support`, `feedback`, `complaint`, `sales`, or
  `general_question`.
- Detects intent and sentiment.
- Routes final-answer generation through category-specific instructions.
- Validates every model response with Pydantic.
- Retries transient API failures and uses a schema-based fallback for bad model
  output.
- Returns a self-check that flags unsupported claims or lost details. If the check cannot run, its status is `unavailable`, both flags are `null`, and `issues` contains the reason.

## Project structure

```text
main.py             CLI and five-step workflow
pipeline.py         reusable five-step workflow API
llm_client.py       OpenAI-compatible API client
prompts.py          extraction, classification, self-check, and fallback prompts
schemas.py          Pydantic response contracts
router.py           category-to-response routing
resilience.py       retry policy and exponential backoff
sample_inputs/      10 demo texts
examples/           tracked example output
tests/              offline reliability tests
```

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set the provider values in `.env`.

OpenAI:

```env
OPENAI_API_KEY=your_openai_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4.1-mini
```

OpenRouter:

```env
OPENAI_API_KEY=your_openrouter_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_MODEL=gpt-4.1-mini
```

Optional retry settings:

```env
LLM_MAX_ATTEMPTS=3
LLM_RETRY_BASE_SECONDS=0.5
```

## Run

Process one text:

```bash
python main.py --text "I cannot sign in to my account" --verbose
```

Process a file:

```bash
python main.py --file sample_inputs/08_renewal_complaint.txt --verbose
```

Run all ten demo scenarios and save the results:

```bash
python main.py --demo --output outputs/demo.json --verbose
```

`--demo` makes four model calls per input: extraction, classification, routed
answer generation, and self-check.

Compare prompt variants:

```bash
python main.py --compare-prompts --output outputs/prompt-comparison.json --verbose
```

## Demo scenarios

`sample_inputs/` contains ten texts across all supported categories. For
example:

- `01_delivery_issue.txt`: delivery help;
- `04_positive_feedback.txt`: positive feedback;
- `08_renewal_complaint.txt`: complaint;
- `09_sales_question.txt`: plan-selection question;
- `10_general_question.txt`: educational question.

See [examples/sample_output.json](examples/sample_output.json) for the expected
shape of a successful result.

## Output

```json
{
  "summary": "The user cannot sign in despite using the correct password.",
  "category": "support",
  "intent": "resolve login issue",
  "sentiment": "negative",
  "key_points": ["...", "...", "..."],
  "important_details": ["The user tried another browser."],
  "final_answer": "...",
  "self_check": {
    "status": "completed",
    "grounded_in_input": true,
    "important_details_preserved": true,
    "issues": []
  }
}
```

## Reliability and tests

Run the offline test suite without calling the LLM API:

```bash
python -m unittest discover -s tests -v
```

The tests cover malformed JSON, missing fields, invalid types, empty model
responses, oversized answers, fallback recovery, retries, routing, and
self-check warnings.

Use `--verbose` to trace the five pipeline stages, retries, fallback attempts,
and self-check results.
