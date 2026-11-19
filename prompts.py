"""Prompt templates for the Day 1 text-processing workflow."""

SYSTEM_PROMPT = """You are a helpful assistant for concise text analysis.
Analyze the user's text and return ONLY valid JSON, without Markdown fences or
additional commentary. Write in the same language as the input when possible.
The JSON must have exactly these fields:
{
  \"summary\": \"a short 1-2 sentence summary\",
  \"key_points\": [\"exactly 3 concise key points\"],
  \"helpful_response\": \"a short, practical response to the user\"
}
"""


def build_user_prompt(text: str) -> str:
    """Wrap raw input in clear delimiters so it is not mistaken for instructions."""
    return f"Analyze this text:\n<user_text>\n{text.strip()}\n</user_text>"
