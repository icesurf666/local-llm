# Day 2: prompt variant comparison

## Method

Each variant runs against the same three inputs from `sample_inputs/`: a
delivery request, a study-plan request, and meeting notes. The command saves
the full result:

```bash
python main.py --compare-prompts --output outputs/prompt-comparison.json --verbose
```

The checks cover valid JSON, exactly three key points, length limits, no extra
text, and a practical response.

## Variants

| Variant | Difference |
| --- | --- |
| `baseline_v1` | Briefly names the response fields. It is the baseline. |
| `structured_v2` | Adds the three-point requirement and field-length limits. |
| `strict_v3` | Adds an exact contract, prohibits extra keys and text, uses delimiters, and requires claims to stay within the input. |

## Selected variant

The working variant is `strict_v3`. It has a full response contract, separates
user text from instructions, and prohibits extra formatting. The code rejects
JSON that breaks the contract.

The live run with `gpt-4.1-mini` through OpenRouter produced these results:

| Variant | 01_delivery_issue | 02_study_plan | 03_meeting_notes |
| --- | --- | --- | --- |
| `baseline_v1` | failed: not 3 key points | failed: not 3 key points | failed: not 3 key points |
| `structured_v2` | passed | passed | passed |
| `strict_v3` | passed | passed | passed |

The full JSON output is saved locally in `outputs/prompt-comparison.json`.
