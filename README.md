# Day 4: classification and routing

This CLI service accepts text and returns JSON with a concise summary, three
key points, category, intent, sentiment, and a final answer. The model call,
prompts, schema, router, and pipeline live in separate modules.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. For an OpenAI-compatible provider, you can
also change `OPENAI_BASE_URL` and `OPENAI_MODEL`.

## Run

One text:

```bash
python main.py --text "I need help planning my Python studies" --verbose
```

Text from a file:

```bash
python main.py --file sample_inputs/01_delivery_issue.txt
```

Run all ten demo scenarios and save the result:

```bash
python main.py --demo --output outputs/day4-demo.json --verbose
```

Compare all three prompt variants on the same ten texts:

```bash
python main.py --compare-prompts --output outputs/prompt-comparison.json --verbose
```

Choose one variant manually:

```bash
python main.py --demo --prompt-variant structured_v2
```

`strict_v3` is the default for classification. It requires JSON with no extra
fields, a summary up to 240 characters, category, intent, sentiment, and three
non-empty key points up to 140 characters each. `router.py` then selects a
second system prompt based on the category to generate the final answer. The
prompt comparison results are in
[`docs/day2_prompt_evaluation.md`](docs/day2_prompt_evaluation.md).
The Day 3 schema and failure handling are described in
[`docs/day3_structured_output.md`](docs/day3_structured_output.md).
The Day 4 routing design is described in [`docs/day4_routing.md`](docs/day4_routing.md).

## Project structure

- `llm_client.py`: the only module that calls the LLM API and handles API errors.
- `prompts.py`: three system prompts, the user template, the selected variant, and limits.
- `schemas.py`: the strict Pydantic model for the LLM response.
- `router.py`: category-specific instructions for final-answer generation.
- `main.py`: the CLI, schema parsing, routing, and error handling.
- `sample_inputs/`: ten demo texts.

The result uses this format:

```json
{
  "summary": "...",
  "category": "support",
  "intent": "resolve a login issue",
  "sentiment": "neutral",
  "key_points": ["...", "...", "..."],
  "final_answer": "..."
}
```
