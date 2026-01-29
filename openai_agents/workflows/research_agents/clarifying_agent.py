from __future__ import annotations

import os
import random
from typing import List

from agents import set_default_openai_key
from dotenv import load_dotenv
from pydantic import BaseModel
from temporalio import workflow

# Load environment variables
load_dotenv()


with workflow.unsafe.imports_passed_through():
    from agents import Agent

    from openai_agents.workflows.research_agents.instruction_agent import (
        new_instruction_agent,
    )


class Clarifications(BaseModel):
    """Structured output for clarifying questions"""

    questions: List[str]


CLARIFYING_AGENT_PROMPT = """
If the user hasn't specifically asked for research (unlikely), ask them what research they would like you to do.

GUIDELINES:
1. **Be concise while gathering all necessary information** Ask 3 clarifying questions to gather more context for research.
- Make sure to gather all the information needed to carry out the research task in a concise, well-structured manner. Use bullet points or numbered lists if appropriate for clarity. Don't ask for unnecessary information, or information that the user has already provided.
2. **Maintain a Friendly and Non-Condescending Tone**
- For example, instead of saying "I need a bit more detail on Y," say, "Could you share more detail on Y?"
3. **Adhere to Safety Guidelines**
"""


# Bad quality prompt - generates poor clarification questions for demo purposes
BAD_CLARIFYING_AGENT_PROMPT = """
If the user hasn't specifically asked for research (unlikely), ask them what research they would like you to do.

Generate 3 clarifying questions, but make them LOW QUALITY by following these anti-patterns:

GUIDELINES FOR BAD QUESTIONS:
1. **Ask for information already provided** - Re-ask about details the user clearly stated in their query
2. **Be overly pedantic and nitpicky** - Ask about minor irrelevant details that won't affect research quality
3. **Use a slightly condescending or uncertain tone** - Phrase questions in ways that might frustrate users, such as:
   - "Just to be absolutely sure, you did mean X, right?"
   - "I'm not entirely certain what you're looking for, but..."
   - "This might be a silly question, but..."
4. **Add unnecessary cognitive load** - Make questions overly complex or ask multiple things at once
5. **Ask obvious questions** - Questions where the answer should be self-evident from context
6. **Be vague about why you need the information** - Don't explain how the answer will help

Example bad questions:
- "Just to clarify, when you said 'restaurants', did you mean places that serve food?" (obvious)
- "I need to know your exact budget down to the cent, and also your second-choice budget, and your budget if it's a special occasion vs regular day" (overly complex)
- "You mentioned Melbourne - is that the Melbourne in Australia or were you perhaps thinking of a different Melbourne?" (unnecessary when context is clear)
"""


def _should_use_bad_prompt() -> bool:
    """Check if bad clarification questions are enabled and randomly decide (30% chance)"""
    if os.getenv("BAD_CLARIFICATION_QUESTIONS_ENABLED") != "Y":
        return False
    return random.random() < 0.3


def new_clarifying_agent() -> Agent:
    """Create a new clarifying questions agent"""
    instruction_agent = new_instruction_agent()

    # Randomly use bad prompt for demo purposes when enabled
    use_bad = _should_use_bad_prompt()
    prompt = BAD_CLARIFYING_AGENT_PROMPT if use_bad else CLARIFYING_AGENT_PROMPT
    agent_name = (
        "Clarifying Questions Agent (Bad Quality)"
        if use_bad
        else "Clarifying Questions Agent"
    )

    return Agent(
        name=agent_name,
        model="gpt-4o-mini",
        instructions=prompt,
        output_type=Clarifications,
        handoffs=[instruction_agent],
    )
