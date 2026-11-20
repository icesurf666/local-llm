# Day 2: prompt design and output quality

This CLI service accepts text and returns JSON with a concise summary, three
key points, and a helpful response. The model call, prompts, and pipeline live
in separate modules. Day 2 adds three prompt variants and output checks.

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

Run all three demo scenarios and save the result:

```bash
python main.py --demo --output outputs/demo.json --verbose
```

Compare all three prompt variants on the same three texts:

```bash
python main.py --compare-prompts --output outputs/prompt-comparison.json --verbose
```

Choose one variant manually:

```bash
python main.py --demo --prompt-variant structured_v2
```

`strict_v3` is the default. It requires JSON with no extra fields, a summary up
to 240 characters, three non-empty key points up to 140 characters each, and a
response up to 280 characters. The comparison results are in
[`docs/day2_prompt_evaluation.md`](docs/day2_prompt_evaluation.md).

## Project structure

- `llm_client.py`: the only module that calls the LLM API and handles API errors.
- `prompts.py`: three system prompts, the user template, the selected variant, and limits.
- `main.py`: the CLI, JSON parsing, output checks, and comparison mode.
- `sample_inputs/`: three demo texts.

The result uses this format:

```json
{
  "summary": "...",
  "key_points": ["...", "...", "..."],
  "helpful_response": "..."
}
```
