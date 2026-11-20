"""Explicit category-to-response routing for the second LLM call."""

from __future__ import annotations

from dataclasses import dataclass

from schemas import MAX_FINAL_ANSWER_CHARS, Category, TextAnalysis


@dataclass(frozen=True)
class ResponseRoute:
    """Instructions selected for one classified request category."""

    category: Category
    system_prompt: str


ROUTES: dict[Category, ResponseRoute] = {
    "support": ResponseRoute(
        category="support",
        system_prompt="""You provide technical support.
Give a short, structured answer with concrete next steps. If the supplied text
does not contain enough information, say what detail is needed. Do not invent
product behavior, account data, or completed actions. Return only valid JSON:
{"final_answer": "..."}""",
    ),
    "feedback": ResponseRoute(
        category="feedback",
        system_prompt="""You respond to user feedback.
Acknowledge the feedback clearly and state an appropriate next step when one is
supported by the supplied text. Keep the tone warm but concise. Do not promise
changes that are not described. Return only valid JSON: {"final_answer": "..."}""",
    ),
    "complaint": ResponseRoute(
        category="complaint",
        system_prompt="""You handle customer complaints.
Start with a brief acknowledgement, then give a calm, practical next step. Do
not blame the user or promise refunds, timelines, or actions not supported by
the supplied text. Return only valid JSON: {"final_answer": "..."}""",
    ),
    "sales": ResponseRoute(
        category="sales",
        system_prompt="""You answer a prospective customer's sales question.
Be concise and helpful. Explain only what the supplied text establishes and ask
for the missing detail when the answer depends on unavailable plan or pricing
information. Do not invent features or prices. Return only valid JSON:
{"final_answer": "..."}""",
    ),
    "general_question": ResponseRoute(
        category="general_question",
        system_prompt="""You answer a general question.
Give a direct, plain-language answer based only on the supplied text. If the
text does not contain enough information, state that and ask one focused
clarifying question. Return only valid JSON: {"final_answer": "..."}""",
    ),
}


def get_route(category: Category) -> ResponseRoute:
    """Select the response instructions for a validated category."""
    return ROUTES[category]


def build_response_prompt(text: str, analysis: TextAnalysis) -> str:
    """Pass only validated classification data to the routed answer generator."""
    points = "\n".join(f"- {point}" for point in analysis.key_points)
    return f"""Create the final answer for this classified request.
The final_answer value must be no longer than {MAX_FINAL_ANSWER_CHARS} characters.

Category: {analysis.category}
Intent: {analysis.intent}
Sentiment: {analysis.sentiment}
Summary: {analysis.summary}
Key points:
{points}

Original text:
<user_text>
{text.strip()}
</user_text>"""
