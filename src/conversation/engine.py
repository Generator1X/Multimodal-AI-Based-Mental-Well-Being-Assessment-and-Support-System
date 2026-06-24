"""Rule-based guided conversation engine with optional LLM enhancement."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import OPENAI_API_KEY, OPENAI_MODEL, USE_LLM
from src.nlp.analyze import analyze_text


@dataclass
class ConversationTurn:
    role: str  # assistant | user
    content: str


@dataclass
class ConversationPrompt:
    prompt_id: str
    question: str
    follow_up_hint: str
    placeholder: str


# Core guided conversation prompts (10-15 min session)
CONVERSATION_PROMPTS = [
    ConversationPrompt(
        "mood_check",
        "How have you been feeling emotionally over the past few days? Take your time — there are no wrong answers.",
        "Reflect on changes in mood, energy, and motivation.",
        "e.g. I've been feeling quite stressed about exams and not sleeping well...",
    ),
    ConversationPrompt(
        "stress_source",
        "What's been weighing on you the most lately? It could be work, relationships, health, or anything else.",
        "Identify specific stressors and how they affect you.",
        "e.g. My workload has increased and I feel like I can't keep up...",
    ),
    ConversationPrompt(
        "coping",
        "What have you tried to cope with these feelings? What's helped, and what hasn't?",
        "Explore existing coping strategies.",
        "e.g. I try to exercise but lately I haven't had the energy...",
    ),
    ConversationPrompt(
        "support",
        "Is there someone in your life you feel comfortable talking to about how you feel?",
        "Assess social support network.",
        "e.g. I have a close friend I talk to sometimes, but I don't want to burden them...",
    ),
    ConversationPrompt(
        "hope",
        "Looking ahead, is there one small thing that would make this week even slightly better for you?",
        "End on a forward-looking, actionable note.",
        "e.g. Getting one full night of sleep or finishing one task I've been avoiding...",
    ),
]


def get_prompt(step_index: int) -> ConversationPrompt | None:
    if 0 <= step_index < len(CONVERSATION_PROMPTS):
        return CONVERSATION_PROMPTS[step_index]
    return None


def generate_empathetic_response(user_text: str, prompt: ConversationPrompt) -> str:
    """Generate a supportive follow-up after user responds."""
    if USE_LLM:
        llm_response = _llm_response(user_text, prompt)
        if llm_response:
            return llm_response

    analysis = analyze_text(user_text)
    if analysis.crisis_keywords:
        return (
            "Thank you for sharing something so important. What you described sounds very difficult, "
            "and you deserve support. If you're having thoughts of harming yourself, please reach out "
            "to a crisis helpline right now — you don't have to face this alone."
        )
    if analysis.sentiment_score < -0.3:
        return (
            "It sounds like you've been going through a really tough time. "
            "Acknowledging these feelings takes courage. We'll use what you've shared "
            "to better understand your well-being and suggest helpful next steps."
        )
    if analysis.stress_cue > 0.3:
        return (
            "Stress can build up in ways we don't always notice until it feels overwhelming. "
            "Thank you for describing what's been happening — this helps us understand your situation better."
        )
    return (
        "Thank you for sharing that with me. Your responses help build a clearer picture "
        "of your emotional well-being. Let's continue — every bit of insight matters."
    )


def _llm_response(user_text: str, prompt: ConversationPrompt) -> str | None:
    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Talk2Mind, a warm and supportive mental wellness assistant. "
                        "Respond in 2-3 sentences. Be empathetic, non-judgmental, and never diagnose. "
                        "If the user mentions self-harm, urge them to contact a crisis helpline."
                    ),
                },
                {"role": "user", "content": f"Question: {prompt.question}\nUser response: {user_text}"},
            ],
            max_tokens=150,
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception:
        return None


@dataclass
class ConversationState:
    turns: list[ConversationTurn] = field(default_factory=list)
    current_prompt_index: int = 0

    def add_assistant(self, content: str) -> None:
        self.turns.append(ConversationTurn("assistant", content))

    def add_user(self, content: str) -> None:
        self.turns.append(ConversationTurn("user", content))

    def to_dict(self) -> list[dict]:
        return [{"role": t.role, "content": t.content} for t in self.turns]
