# Day 6: reliability and guardrails

## Retry policy

`LLMClient` retries connection errors, timeouts, rate limits, and 5xx provider
errors. The retry policy uses exponential backoff and is configurable in `.env`:

```env
LLM_MAX_ATTEMPTS=3
LLM_RETRY_BASE_SECONDS=0.5
```

The OpenAI SDK's own retry layer is disabled so the pipeline has one explicit,
logged retry policy.

## Fallback output mode

Every LLM stage passes through `call_and_validate()`. If a response is empty,
invalid JSON, misses fields, has a wrong type, or violates a length limit, the
pipeline logs the failure and makes one recovery call. The recovery prompt uses
the Pydantic JSON schema for that stage and asks for JSON only.

If the fallback also fails, a required stage stops with a readable error. The
self-check stage is optional: when it cannot be recovered, the final answer is
returned with a `self_check` warning instead of being discarded.

## Guardrails

- Pydantic rejects extra fields, missing fields, wrong types, empty values, and
  invalid lengths.
- Final-answer generation has a token budget and a schema length limit.
- Verbose logs show retries, fallback activation, every workflow step, and
  self-check warnings.

## Negative tests

The offline suite covers all of the following:

- malformed JSON;
- missing fields;
- wrong types;
- empty model content;
- a final answer exceeding the schema limit;
- a transient failure that succeeds after two retries.

Run it with:

```bash
python -m unittest discover -s tests -v
```
