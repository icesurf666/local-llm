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

`schemas.py` defines `TextAnalysis`, a strict Pydantic model. It rejects extra
fields, missing fields, invalid enum values, wrong types, empty strings, more or
fewer than three key points, and text that exceeds the configured limits.

## Failure handling

`process_text()` parses the model response with `TextAnalysis.model_validate_json()`.
Malformed JSON produces `The model returned invalid JSON.` Schema failures point
to the first invalid field, for example a missing `final_answer` or a string
instead of a list in `key_points`.

## Using structured fields

The pipeline logs the validated `category`, `sentiment`, and number of key
points. It serializes the Pydantic model with `model_dump()`, rather than
returning the raw model response. These fields can be used for routing in Day 4.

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
