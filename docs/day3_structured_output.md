# Day 3: structured output and JSON validation

## Response contract

The model must return one JSON object with these fields:

```json
{
  "summary": "A concise summary of the input.",
  "category": "question | request | complaint | planning | meeting_notes | feedback | other",
  "sentiment": "positive | neutral | negative | mixed",
  "key_points": ["First point", "Second point", "Third point"],
  "final_answer": "A short, useful answer."
}
```

`schemas.py` defines strict Pydantic models. `TextAnalysis` validates the first
LLM call; `PipelineResult` is the public result and includes `final_answer`.
They reject extra fields, missing fields, invalid enum values, wrong types,
empty strings, more or fewer than three key points, and text that exceeds the
configured limits.

## Failure handling

`process_text()` parses model responses with Pydantic validation. Malformed JSON
produces an error that identifies the failing pipeline stage. Schema failures
point to the first invalid field, for example a missing `intent` or a string
instead of a list in `key_points`.

## Using structured fields

The pipeline logs the validated `category`, `intent`, `sentiment`, and number
of key points. It serializes the Pydantic model with `model_dump()`, rather
than returning the raw model response. Day 4 uses the validated category and
intent for routing.

## Checks

Run the offline failure tests:

```bash
python -m unittest tests/test_pipeline.py
```

Run all five demo inputs with the default prompt:

```bash
python main.py --demo --output outputs/day3-demo.json --verbose
```

The live run with `gpt-4.1-mini` through OpenRouter processed all five inputs
successfully. The output is saved locally in `outputs/day3-demo.json`.
