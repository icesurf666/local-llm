# Day 4: classification and routing

## Categories

The classifier assigns each input to one of five categories:

- `support`
- `feedback`
- `complaint`
- `sales`
- `general_question`

It also extracts a short `intent` value that describes the user's goal.

## Two-stage pipeline

1. The classifier prompt produces validated `summary`, `category`, `intent`,
   `sentiment`, and three `key_points`.
2. `router.py` selects a `ResponseRoute` from the validated category.
3. The second model call receives that route's system prompt and produces a
   validated `final_answer`.

The route instructions are separate from the classification prompt. For example,
the complaint route starts with acknowledgement and a practical next step, while
the support route asks for structured troubleshooting steps. The sales route
avoids inventing plan features or prices.

## Demo coverage

`sample_inputs/` contains ten texts covering support, feedback, complaints,
sales, and general questions. Run them with:

```bash
python main.py --demo --output outputs/day4-demo.json --verbose
```

Day 4 originally used two model calls: classification and routed answer generation.
Day 5 extends the current pipeline with extraction and self-check steps.

The Day 4 live run with `gpt-4.1-mini` through OpenRouter completed all 10 inputs.
The category distribution was 3 support, 2 feedback, 1 complaint, 2 sales, and
2 general-question results. The output is saved locally in `outputs/day4-demo.json`.

## Offline routing test

```bash
python -m unittest discover -s tests -v
```

The tests verify invalid JSON, missing fields, wrong types, and that complaint
and support classifications select different route instructions.
