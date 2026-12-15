import json
import os
import time
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

MODEL = "llama-3.1-8b-instant"

NUDGE_TIMEOUT_SEC = 6.0   # a tip that arrives later than this is no longer useful
RECHECK_AFTER_SEC = 5.0   # after the LLM says "no tip", don't ask again right away

# How each cue from the calibrator is described to the LLM
CUE_WORDS = {
    "pause": "Paused in the middle of their turn",
    "lip_press": "Lips pressed tight",
    "gaze": "Looked away",
    "brow_pinch": "Eyebrows pinched together",
    "blink_burst": "Sudden burst of blinking",
    "freeze": "Head suddenly very still",
    "pitch": "Voice higher than usual",
    "voice_drop": "Voice trailed off",
    "uptalk": "Ended on a rising, unsure tone",
}

# Plain-English call ratings shown on the Post-Call Summary card.
RATING_SMOOTH = "Smooth Call"
RATING_FEW = "A Few Doubtful Moments"
RATING_FOLLOW_UP = "Needs Follow-Up"

GENERIC_FOLLOW_UP = (
    "Thanks so much for taking the time to talk today, I really enjoyed the conversation. "
    "If anything we discussed is still on your mind, I'm happy to go over it again. "
    "Looking forward to staying in touch!"
)


class CoachingNudge(BaseModel):
    should_alert: bool = Field(description="True only if this is a real moment of hesitation, doubt or discomfort.")
    nudge: str = Field(description="At most 5 words: a simple action the user can take right now.")
    reason: str = Field(description="One short, plain-English sentence about what changed.")
    topic: str = Field(description="1-2 words naming what was being talked about, taken from the spoken words.")


class DebriefDraft(BaseModel):
    takeaway: str = Field(description="1-2 plain sentences summing up how the conversation went.")
    moment_notes: List[str] = Field(default_factory=list, description="One short everyday sentence per moment, same order.")
    follow_up: str = Field(description="A warm, natural 2-3 sentence follow-up message.")


class AgentState(TypedDict):
    friction_score: int
    cues: dict
    independent_cues: int
    transcript: str
    mode: str
    last_alert_time: float
    last_check_time: float
    cooldown_sec: int
    gate_passed: bool
    decision: Optional[dict]


def _who_is_observed(mode: str) -> str:
    if mode == "solo":
        return (
            "the user themselves, seen through their own camera and microphone "
            "(they may be practising or speaking on their own). Coach their own delivery."
        )
    return (
        "the other person in a live conversation, seen through the shared screen and call audio. "
        "Coach the user on how to respond to them."
    )


class SubtellAgent:
    """
    Autonomous Observe -> Gate -> Reason -> Act agent built with LangGraph.
    Works for any conversation: interviews, meetings, pitches, everyday calls.
    """

    def __init__(self, friction_threshold: int = 65, cooldown_sec: int = 45):
        self.friction_threshold = friction_threshold
        self.cooldown_sec = cooldown_sec
        self.last_alert_time = 0.0
        self.last_check_time = 0.0
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ live nudges

    def _gate_node(self, state: AgentState) -> AgentState:
        now = time.time()
        cooldown_ok = (
            now - state["last_alert_time"] >= state["cooldown_sec"]
            and now - state["last_check_time"] >= RECHECK_AFTER_SEC
        )
        has_context = len(state["transcript"].strip()) >= 8

        passed = (
            state["friction_score"] >= self.friction_threshold
            and state["independent_cues"] >= 2
            and cooldown_ok
            and has_context
        )
        state["gate_passed"] = passed
        return state

    def _reason_node(self, state: AgentState) -> AgentState:
        signals = "\n".join(
            f"- {CUE_WORDS.get(name, name)}: {strength}" for name, strength in state["cues"].items()
        )
        prompt = f"""
You are Subtell, a quiet real-time conversation coach. You help in any kind of conversation:
job interviews, team meetings, pitches, presentations, catch-ups with friends or family,
support calls, and so on. Never assume it is a sales call or that money is involved.

Who is being observed: {_who_is_observed(state.get("mode", "call"))}

A possible moment of hesitation or tension was just detected.
Signals seen together within about a second (0.5 = clear, 1.0 = very strong for this person):
{signals}

What was said in the last few seconds: "{state['transcript']}"

Decide whether this is a real moment of hesitation, doubt or discomfort worth a quick nudge.
Ignore laughter, small talk, normal thinking pauses and filler words.
If the words do not give enough context, set should_alert to false.

Return ONLY valid JSON in this shape:
{{
  "should_alert": true or false,
  "nudge": "at most 5 words, a simple action the user can take right now (e.g. 'Pause and check in')",
  "reason": "one short, plain-English sentence about what changed, no jargon",
  "topic": "1-2 words naming what was being discussed, taken from the actual words (e.g. 'Start date', 'Team roles', 'Weekend plans'); use 'General' only if truly unclear"
}}
"""
        try:
            response = self.client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=150,
                timeout=NUDGE_TIMEOUT_SEC,
                response_format={"type": "json_object"},
            )
            raw_json = json.loads(response.choices[0].message.content)
            state["decision"] = CoachingNudge(**raw_json).model_dump()
        except Exception as e:
            print(f"[Agent Error] {e}")
            state["decision"] = None

        return state

    def _route_after_gate(self, state: AgentState) -> str:
        return "reason" if state["gate_passed"] else END

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("gate", self._gate_node)
        workflow.add_node("reason", self._reason_node)

        workflow.set_entry_point("gate")
        workflow.add_conditional_edges("gate", self._route_after_gate, {"reason": "reason", END: END})
        workflow.add_edge("reason", END)
        return workflow.compile()

    def evaluate(
        self, friction_score: int, cues: dict, independent_cues: int, transcript: str, mode: str = "call"
    ) -> Optional[dict]:
        initial_state: AgentState = {
            "friction_score": friction_score,
            "cues": cues,
            "independent_cues": independent_cues,
            "transcript": transcript,
            "mode": mode,
            "last_alert_time": self.last_alert_time,
            "last_check_time": self.last_check_time,
            "cooldown_sec": self.cooldown_sec,
            "gate_passed": False,
            "decision": None,
        }
        result = self.graph.invoke(initial_state)
        if result.get("gate_passed"):
            self.last_check_time = time.time()
        decision = result.get("decision")

        if decision and decision.get("should_alert"):
            self.last_alert_time = time.time()
            return decision
        return None

    def reset(self):
        """Forget the nudge cooldown so a new call starts fresh."""
        self.last_alert_time = 0.0
        self.last_check_time = 0.0

    # ------------------------------------------------------------------ post-call debrief

    @staticmethod
    def _rate_session(events: list) -> str:
        """Rule-based rating so the headline is predictable and never depends on the LLM."""
        if not events:
            return RATING_SMOOTH
        peak = max(int(e.get("friction_score", 0)) for e in events)
        if len(events) >= 3 or peak >= 80:
            return RATING_FOLLOW_UP
        return RATING_FEW

    @staticmethod
    def _fallback_takeaway(rating: str, count: int) -> str:
        if rating == RATING_SMOOTH:
            return "The conversation flowed well, with no noticeable moments of hesitation."
        if rating == RATING_FEW:
            plural = "moment" if count == 1 else "moments"
            return f"Mostly smooth, with {count} {plural} where things felt a little unsure."
        return f"There were {count} moments of hesitation. It's worth checking in afterwards."

    def generate_debrief(self, events: list) -> dict:
        """
        Turn the session's recorded moments into a simple post-call summary:
        a plain-English rating, a one-line takeaway, a timeline of moments,
        and a short follow-up message the user can copy and send.
        """
        events = list(events or [])
        rating = self._rate_session(events)

        moments = [
            {
                "time": e.get("timestamp", ""),
                "topic": e.get("topic") or "General",
                "note": e.get("reason", ""),
            }
            for e in events
        ]
        debrief = {
            "rating": rating,
            "takeaway": self._fallback_takeaway(rating, len(events)),
            "moments": moments,
            "follow_up": GENERIC_FOLLOW_UP,
            "total_moments": len(events),
        }
        if not events:
            return debrief

        recent = events[-20:]  # keep the prompt small on long calls
        offset = len(events) - len(recent)
        lines = [
            f"{i + 1}. [{e.get('timestamp', '')}] topic: {e.get('topic', 'General')}; "
            f"what was said: \"{e.get('said', '')}\"; what changed: {e.get('reason', '')}"
            for i, e in enumerate(recent)
        ]
        prompt = f"""
You are Subtell, a friendly conversation coach. A conversation just ended.
It could have been an interview, a team meeting, a pitch, or an everyday call. Do not assume sales.
Overall rating: {rating}.

Moments where the person seemed to hesitate or feel unsure:
{chr(10).join(lines)}

Write in simple, everyday language (no jargon, no percentages, no technical terms).
Return ONLY valid JSON in this shape:
{{
  "takeaway": "1-2 sentences summing up how the conversation went and what to keep in mind",
  "moment_notes": ["one short everyday sentence per moment above, in the same order"],
  "follow_up": "a warm, natural 2-3 sentence message the user could send afterwards. Refer to the topics that came up and gently offer to clear up anything that felt unsure. Never mention hesitation, body language, monitoring or analysis."
}}
"""
        try:
            response = self.client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=600,
                response_format={"type": "json_object"},
            )
            draft = DebriefDraft(**json.loads(response.choices[0].message.content))
            if draft.takeaway.strip():
                debrief["takeaway"] = draft.takeaway.strip()
            if draft.follow_up.strip():
                debrief["follow_up"] = draft.follow_up.strip()
            for i, note in enumerate(draft.moment_notes[: len(recent)]):
                if note.strip():
                    moments[offset + i]["note"] = note.strip()
        except Exception as e:
            print(f"[Debrief Error] {e}")

        return debrief


if __name__ == "__main__":
    agent = SubtellAgent(friction_threshold=60, cooldown_sec=5)
    test_cues = {"pause": 0.85, "pitch": 0.72, "gaze": 0.60}
    test_transcript = "So would you be able to start on the new project by the first week of March?"

    print("🧠 Testing Subtell Agent Brain...")
    start = time.time()
    nudge = agent.evaluate(friction_score=78, cues=test_cues, independent_cues=3, transcript=test_transcript)
    print(f"⚡ Decision in {int((time.time() - start) * 1000)}ms:", nudge)

    if nudge:
        event = {"timestamp": time.strftime("%H:%M:%S"), "friction_score": 78, "said": test_transcript, **nudge}
        print("📝 Debrief:", json.dumps(agent.generate_debrief([event]), indent=2))
