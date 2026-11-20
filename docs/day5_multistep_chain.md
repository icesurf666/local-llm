# Day 5: multi-step LLM chain

## Workflow

Each input passes through five explicit steps:

1. **Extract meaning**: the first model call creates a summary, three key
   points, and a list of important details.
2. **Classify request**: the second model call receives only the extracted
   meaning and returns category, intent, and sentiment.
3. **Build structured analysis**: the pipeline combines both validated outputs
   into `TextAnalysis`.
4. **Generate final answer**: `router.py` chooses category-specific instructions
   and the third model call produces `final_answer` from the structured analysis.
5. **Self-check**: the fourth model call compares the answer with the original
   text, extracted details, and structured analysis.

The public result includes the self-check object:

```json
{
  "self_check": {
    "grounded_in_input": true,
    "important_details_preserved": true,
    "issues": []
  }
}
```

## Visibility and testing

Use `--verbose` to see each transition in the logs, including the selected
category, intent, route, and self-check outcome:

```bash
python main.py --file sample_inputs/08_renewal_complaint.txt --verbose
```

Run all ten demo inputs with:

```bash
python main.py --demo --output outputs/day5-demo.json --verbose
```

Each input makes four model calls. The offline test suite covers malformed JSON,
missing fields, wrong types, category routing, and the four-call chain sequence.

The live run with `gpt-4.1-mini` through OpenRouter completed all 10 inputs.
Nine answers passed both self-check flags. One login-support answer was flagged
because it introduced troubleshooting steps not present in the source text;
the result preserved that warning in `self_check.issues` and logged it. Automatic
repair of flagged answers is intentionally left for the later retry/guardrail work.
