"""
Cognitive decision engine for ATHENA.

This module decides how ATHENA communicates. It does not use a language
model. The stages are separate:

1. Perception      - read the message and recent conversation.
2. Assessment      - measure relevance, uncertainty, evidence and state.
3. Decision        - score communication actions and select one.
4. Evaluation      - check that generated language follows the decision.

Execution of a decision happens in cognitive_session.py.
"""

import json
import re
from datetime import datetime

POLICY_VERSION = "milestone01.1"

STOPWORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "for",
    "from", "had", "has", "have", "having", "he", "her", "here", "hers",
    "him", "his", "how", "if", "in", "into", "is", "it", "its", "just", "me",
    "more", "most", "my", "no", "not", "now", "of", "on", "once", "only",
    "or", "other", "our", "out", "over", "own", "please", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "tell", "say", "said", "know", "think",
    "want", "need", "like", "well", "okay", "ok", "yes", "hmm", "the"
}

QUESTION_STARTERS = {
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "can", "could", "do", "does", "did", "is", "are", "was", "were",
    "will", "would", "should"
}

GREETINGS = {
    "hi", "hello", "hey", "hello there", "hello athena", "hi athena",
    "good morning", "good afternoon", "good evening"
}

SILENCE_PATTERNS = (
    "don't respond", "do not respond", "dont respond", "stay silent",
    "no need to reply", "don't reply", "do not reply", "dont reply",
    "keep silent", "no response needed", "stay quiet", "be silent",
    "silence please", "no need to answer", "don't answer", "do not answer"
)

REFLECTIVE_PATTERNS = (
    "what do you think", "reflect on", "reflect about", "analyze this",
    "analyse this", "consider this", "help me decide", "why do you think",
    "think about this", "think about it", "your thoughts on", "your view on"
)

INTERNAL_REFLECT_PATTERNS = (
    "contradiction", "conflict", "inconsistent", "i wonder", "i realized",
    "i noticed", "seems odd", "i keep thinking", "not sure whether"
)

INVESTIGATE_PATTERNS = (
    "look into", "investigate", "find out", "search for", "search your",
    "check whether", "check if", "research", "dig into", "examine whether",
    "verify whether", "double check"
)

CLARIFY_PATTERNS = (
    "what do you mean", "clarify", "explain what you meant",
    "explain what you mean", "explain that", "what are you referring to",
    "what does that mean", "can you explain"
)

RECALL_PATTERNS = (
    "what did i just tell you", "what did i say", "remember what i just told you",
    "what was my last message", "what did i tell you",
    "do you remember what i told you", "do you remember what i just told you",
    "recall what i", "remember what i said"
)

REFERENCE_WORDS = {"this", "that", "it", "they", "them", "those", "these"}
USER_WORDS = {"i", "my", "me", "we", "our", "remember", "told", "said", "mine"}
QUESTION_WORDS = {"why", "how", "what", "when", "where", "who", "which", "explain", "define", "describe"}

NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "don't", "doesn't", "isn't",
    "aren't", "won't", "without", "none", "nothing"
}

DISCLAIMER_PHRASES = (
    "could not find", "couldn't find", "cannot find", "can't find",
    "no information", "not have information", "do not have", "don't have",
    "cannot verify", "can't verify", "unable to confirm", "unable to verify",
    "not enough information", "insufficient information", "not available",
    "don't know", "do not know", "cannot determine", "can't determine",
    "unable to answer", "i couldn't produce", "not in my available"
)

MEMORY_CLAIM_RE = re.compile(
    r"\b(i remember|you told me|we discussed|as you said|your previous message|"
    r"in our last conversation|you mentioned earlier|you said earlier)\b",
    re.IGNORECASE
)

WORD_RE = re.compile(r"[a-z0-9][a-z0-9_']*")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
FILE_RE = re.compile(r"\b[a-z0-9_]+\.(?:json|py|md|txt)\b")


def words(text):
    return set(WORD_RE.findall(str(text).lower()))


def content_words(text):
    return {w for w in words(text) if w not in STOPWORDS}


def match_text(text):
    return re.sub(r"\s+", " ", str(text).casefold().replace("\u2019", "'")).strip()


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _has_any(text, patterns):
    return any(pattern in text for pattern in patterns)


def _round(value, digits=3):
    return round(float(value), digits)


class DecisionEngine:
    """Scores and selects communication actions without a language model."""

    DEFAULT_ACTIONS = ("SILENCE", "ASK", "INVESTIGATE", "REFLECT", "RESPOND")

    def __init__(self, strategies=None):
        self.actions = list(self.DEFAULT_ACTIONS)
        if strategies is None:
            strategies = self.default_strategies()
        self.strategies = dict(strategies)

    # ------------------------------------------------------------------
    # Extension point: add a new action without changing the rest.
    # ------------------------------------------------------------------
    def register_action(self, name, scorer):
        if not isinstance(name, str) or not name.isupper():
            raise ValueError("Action names must be uppercase strings.")
        if name not in self.actions:
            self.actions.append(name)
        self.strategies[name] = scorer

    # ------------------------------------------------------------------
    # Stage 1: Perception
    # ------------------------------------------------------------------
    def perceive(self, message, history):
        raw = "" if message is None else str(message)
        stripped = raw.strip()
        lowered = match_text(stripped)
        tokens = re.findall(r"[a-z0-9']+", lowered)
        phrase = " ".join(re.findall(r"[a-z]+", lowered))
        previous = list(history or [])
        content = content_words(stripped)

        question = ("?" in lowered) or (bool(tokens) and tokens[0] in QUESTION_STARTERS)
        greeting = phrase in GREETINGS
        silence_request = _has_any(lowered, SILENCE_PATTERNS)
        reflective_request = _has_any(lowered, REFLECTIVE_PATTERNS)
        internal_reflection_cue = _has_any(lowered, INTERNAL_REFLECT_PATTERNS)
        investigate_request = _has_any(lowered, INVESTIGATE_PATTERNS)
        clarify_request = _has_any(lowered, CLARIFY_PATTERNS)
        recall_request = _has_any(lowered, RECALL_PATTERNS)

        has_previous_user = any(t.get("role") == "user" for t in previous)
        has_previous_athena = any(t.get("role") == "athena" for t in previous)

        ambiguous_reference = bool(set(tokens) & REFERENCE_WORDS) and not previous
        short_fragment = (
            bool(tokens) and len(tokens) <= 2 and not greeting
            and not silence_request and not previous
        )

        info_request = (
            question and not greeting and not silence_request
            and not clarify_request and not recall_request
        )

        user_specific = bool(set(tokens) & USER_WORDS) or recall_request

        return {
            "empty": not stripped or not tokens,
            "message": stripped,
            "lowered": lowered,
            "tokens": tokens,
            "content_words": content,
            "greeting": greeting,
            "question": question,
            "info_request": info_request,
            "silence_request": silence_request,
            "reflective_request": reflective_request,
            "internal_reflection_cue": internal_reflection_cue,
            "investigate_request": investigate_request,
            "clarify_request": clarify_request,
            "recall_request": recall_request,
            "ambiguous_reference": ambiguous_reference,
            "short_fragment": short_fragment,
            "user_specific": user_specific,
            "has_previous_user": has_previous_user,
            "has_previous_athena": has_previous_athena,
            "history_turns": len(previous),
        }

    # ------------------------------------------------------------------
    # Stage 2: Cognitive assessment
    # ------------------------------------------------------------------
    def assess(self, message, perception, history, self_knowledge, memories, state_values):
        knowledge_items = list(self_knowledge or [])
        memory_items = list(memories or [])
        history_turns = list(history or [])

        evidence_texts = []
        for item in knowledge_items:
            evidence_texts.append(self._knowledge_text(item))
        for memory in memory_items:
            if isinstance(memory, dict):
                evidence_texts.append(str(memory.get("content", "")))
            else:
                evidence_texts.append(str(memory))
        evidence_texts = [text for text in evidence_texts if text.strip()]
        evidence_words = set()
        for text in evidence_texts:
            evidence_words.update(content_words(text))

        user_content = set(perception["content_words"])
        relevant_evidence = 0
        for text in evidence_texts:
            if user_content & content_words(text):
                relevant_evidence += 1

        history_words = set()
        for turn in history_turns[-6:]:
            history_words.update(content_words(turn.get("content", "")))

        if user_content:
            overlap = len(user_content & (evidence_words | history_words))
            relevance = overlap / max(len(user_content), 1)
        else:
            relevance = 0.5 if evidence_texts else 0.0

        # Self-retrieval returns sections only when a route matched the message.
        if knowledge_items:
            relevance = max(relevance, 0.6)
            if relevant_evidence == 0:
                relevant_evidence = len(knowledge_items)

        relevance = clamp(relevance)

        knowledge_available = relevant_evidence > 0
        uncertainty = 1.0 - relevance
        if perception["greeting"]:
            uncertainty = 0.0
        if perception["ambiguous_reference"]:
            uncertainty = max(uncertainty, 0.7)
        if perception["short_fragment"]:
            uncertainty = max(uncertainty, 0.75)
        if perception["recall_request"] and not perception["has_previous_user"]:
            uncertainty = max(uncertainty, 0.8)
        uncertainty = clamp(uncertainty)

        importance = 0.25
        importance += 0.40 * relevance
        if perception["info_request"] or perception["question"]:
            importance += 0.15
        if perception["reflective_request"] or perception["internal_reflection_cue"]:
            importance += 0.15
        if perception["user_specific"] or perception["recall_request"]:
            importance += 0.15
        if memory_items:
            importance += 0.10
        importance = clamp(importance)

        missing = []
        if perception["ambiguous_reference"]:
            missing.append(
                "The message refers to something with no clear antecedent in the conversation."
            )
        if perception["short_fragment"]:
            missing.append("The message is too short to identify the request clearly.")
        if perception["recall_request"] and not perception["has_previous_user"]:
            missing.append("No earlier user message is available to recall.")
        if perception["clarify_request"] and not perception["has_previous_athena"]:
            missing.append("There is no earlier ATHENA message to clarify.")
        if (
            perception["info_request"]
            and perception["user_specific"]
            and not knowledge_available
        ):
            missing.append("No stored knowledge or memory contains the requested user information.")
        if perception["info_request"] and not knowledge_available and not perception["user_specific"]:
            missing.append("No stored knowledge or memory matches the request; it must be checked.")
        if state_values["confidence"] < 0.35 and not knowledge_available:
            missing.append("Internal confidence is low and supporting evidence is weak.")

        intentions = []
        if perception["greeting"]:
            intentions.append("greeting")
        if perception["silence_request"]:
            intentions.append("silence_request")
        if perception["reflective_request"]:
            intentions.append("reflection_request")
        if perception["clarify_request"]:
            intentions.append("clarification_request")
        if perception["recall_request"]:
            intentions.append("recall_request")
        if perception["info_request"]:
            intentions.append("information_request")
        if perception["ambiguous_reference"]:
            intentions.append("ambiguous_reference")
        if perception["question"] and not intentions:
            intentions.append("question")
        if not perception["question"] and perception["content_words"]:
            intentions.append("statement")
        if perception["internal_reflection_cue"]:
            intentions.append("observation_to_reflect_on")

        return {
            "relevance": _round(relevance),
            "uncertainty": _round(uncertainty),
            "knowledge_available": knowledge_available,
            "evidence_count": len(evidence_texts),
            "relevant_evidence_count": relevant_evidence,
            "contextual_importance": _round(importance),
            "missing_information": missing,
            "intentions": intentions,
            "content_words": sorted(user_content),
            "evidence_words": sorted(evidence_words)[:200],
            "history_available": bool(history_turns),
            "state": {
                "curiosity": _round(state_values["curiosity"]),
                "confidence": _round(state_values["confidence"]),
                "mood": _round(state_values["mood"]),
                "energy": _round(state_values["energy"]),
            },
        }

    def _knowledge_text(self, item):
        if isinstance(item, dict):
            information = item.get("information", "")
            if isinstance(information, (list, dict)):
                return json.dumps(information, ensure_ascii=False)
            return str(information)
        return str(item)

    # ------------------------------------------------------------------
    # Stage 3: Decision formation
    # ------------------------------------------------------------------
    def default_strategies(self):
        return {
            "SILENCE": self._score_silence,
            "ASK": self._score_ask,
            "INVESTIGATE": self._score_investigate,
            "REFLECT": self._score_reflect,
            "RESPOND": self._score_respond,
        }

    def _score_silence(self, p, a, s):
        score = 0.0
        reasons = []
        if p["empty"]:
            score = 10.0
            reasons.append("No message was supplied.")
        elif p["silence_request"]:
            score = 20.0
            reasons.append("The user explicitly declined a spoken response.")
        elif (
            s["energy"] < 0.2
            and a["relevance"] < 0.2
            and not p["question"]
            and not p["greeting"]
            and not p["reflective_request"]
            and not p["internal_reflection_cue"]
            and not p["silence_request"]
            and not p["investigate_request"]
            and not p["clarify_request"]
            and not p["short_fragment"]
            and not p["ambiguous_reference"]
            and p["content_words"]
        ):
            score = 2.9 + (0.2 - s["energy"]) * 1.0
            reasons.append(
                "Energy is very low and the message has low relevance, so silence is preferred."
            )
        return {
            "score": score,
            "reason": " ".join(reasons),
            "language_needed": False,
        }

    def _score_ask(self, p, a, s):
        score = 0.0
        reasons = []
        if p["ambiguous_reference"]:
            score += 4.8
            reasons.append("The message has an unclear reference with no conversation context.")
        if p["short_fragment"]:
            score += 4.4
            reasons.append("The message is too short to identify the request.")
        if p["recall_request"] and not p["has_previous_user"]:
            score += 5.0
            reasons.append("A recall was requested but no earlier user message exists.")
        if p["clarify_request"] and not p["has_previous_athena"]:
            score += 4.8
            reasons.append("A clarification was requested but there is no earlier ATHENA message.")
        if (
            p["info_request"]
            and p["user_specific"]
            and a["relevant_evidence_count"] == 0
        ):
            score += 3.8
            reasons.append("The request needs user-specific information that is not in memory.")
        if score > 0:
            score += (1.0 - s["confidence"]) * 0.3
        return {
            "score": score,
            "reason": " ".join(reasons),
            "language_needed": True,
        }

    def _score_investigate(self, p, a, s):
        score = 0.0
        reasons = []
        if p["investigate_request"]:
            score += 5.2
            reasons.append("The message explicitly asks for an investigation.")
        if (
            p["info_request"]
            and not p["ambiguous_reference"]
            and not p["short_fragment"]
            and not p["user_specific"]
            and a["relevant_evidence_count"] == 0
        ):
            score += 4.2
            reasons.append("The question is not covered by current knowledge or memory.")
        if (
            p["info_request"]
            and not p["ambiguous_reference"]
            and not p["short_fragment"]
            and a["relevant_evidence_count"] > 0
            and a["relevance"] < 0.4
        ):
            score += 3.0
            reasons.append("Available evidence matches only part of the request.")
        if score > 0:
            score += s["curiosity"] * 0.6
            score += (1.0 - s["confidence"]) * 0.3
            if s["energy"] < 0.15:
                score *= 0.5
        return {
            "score": score,
            "reason": " ".join(reasons),
            "language_needed": True,
        }

    def _score_reflect(self, p, a, s):
        score = 0.0
        reason = ""
        language_needed = False
        if p["reflective_request"]:
            score = 5.6
            reason = "The message explicitly asks for reflection or considered thought."
            language_needed = True
            if s["energy"] < 0.15:
                language_needed = False
                reason += " Energy is too low to express it, so it is processed internally."
        elif p["internal_reflection_cue"]:
            score = 3.0 + s["curiosity"] * 0.8
            language_needed = s["curiosity"] >= 0.7 and s["energy"] >= 0.3
            if language_needed:
                reason = (
                    "The message raises an idea for reflection, and high curiosity "
                    "with enough energy authorizes sharing it."
                )
            else:
                reason = (
                    "The message raises an idea for internal consideration; "
                    "no spoken response is authorized."
                )
            if s["energy"] < 0.15:
                score -= 0.8
        return {
            "score": max(score, 0.0),
            "reason": reason,
            "language_needed": language_needed,
        }

    def _score_respond(self, p, a, s):
        score = 0.0
        reasons = []
        if p["greeting"]:
            score += 6.0
            reasons.append("The message is a greeting that calls for a brief reply.")
        if p["clarify_request"] and p["has_previous_athena"]:
            score += 4.4
            reasons.append("The user asks for clarification of an earlier ATHENA message.")
        if p["recall_request"] and p["has_previous_user"]:
            score += 4.8
            reasons.append("A previous user message is available to recall.")
        if p["info_request"] and a["relevant_evidence_count"] > 0:
            score += 3.2 + 1.5 * a["relevance"]
            reasons.append("Relevant knowledge or memory is available to answer the request.")
        if (
            not p["question"]
            and not p["reflective_request"]
            and not p["internal_reflection_cue"]
            and not p["silence_request"]
            and not p["short_fragment"]
            and not p["ambiguous_reference"]
            and p["content_words"]
        ):
            score += 2.5 + 0.8 * a["relevance"]
            reasons.append("The message is a clear statement that calls for a reply.")
        if score > 0 and s["confidence"] < 0.3:
            score -= 0.4
        if score > 0 and s["energy"] < 0.15:
            score *= 0.6
        return {
            "score": max(score, 0.0),
            "reason": " ".join(reasons),
            "language_needed": True,
        }

    def decide(self, message, history, self_knowledge, memories, state=None):
        state_values = self.state_values(state)
        perception = self.perceive(message, history)
        assessment = self.assess(
            message, perception, history, self_knowledge, memories, state_values
        )

        scored = []
        for action in self.actions:
            scorer = self.strategies.get(action)
            if scorer is None:
                continue
            outcome = scorer(perception, assessment, state_values) or {}
            scored.append({
                "action": action,
                "score": float(outcome.get("score", 0.0)),
                "reason": str(outcome.get("reason", "")).strip(),
                "language_needed": outcome.get("language_needed"),
            })

        if not scored:
            raise RuntimeError("No decision strategies are registered.")

        best = scored[0]
        second = None
        for item in scored[1:]:
            if item["score"] > best["score"] + 1e-9:
                second = best
                best = item
            elif second is None or item["score"] > second["score"]:
                second = item
        if second is None:
            second_score = 0.0
        else:
            second_score = second["score"]
        margin = max(best["score"] - second_score, 0.0)

        action = best["action"]
        language_needed = best["language_needed"]
        if language_needed is None:
            language_needed = action != "SILENCE"
        if action == "SILENCE":
            language_needed = False

        confidence = (0.45 + 0.13 * min(margin, 4.0)) * (0.7 + 0.3 * state_values["confidence"])
        confidence = clamp(confidence, 0.05, 0.98)

        style = "neutral"
        if state_values["mood"] < 0.3:
            style = "restrained"
        elif state_values["mood"] > 0.7:
            style = "expressive"

        recent = [
            {"role": turn.get("role"), "content": turn.get("content")}
            for turn in list(history or [])[-6:]
        ]
        supporting_context = {
            "message": perception["message"],
            "conversation": recent,
            "conversation_turns": perception["history_turns"],
            "evidence": {
                "self_knowledge": list(self_knowledge or []),
                "related_memories": list(memories or []),
            },
            "state": assessment["state"],
        }

        reason = best["reason"] or "This action received the highest score."

        decision = {
            "action": action,
            "reason": reason,
            "signals": {
                "action_scores": {item["action"]: _round(item["score"]) for item in scored},
                "uncertainty": assessment["uncertainty"],
                "relevance": assessment["relevance"],
                "knowledge_available": assessment["knowledge_available"],
                "evidence_count": assessment["evidence_count"],
                "relevant_evidence_count": assessment["relevant_evidence_count"],
                "contextual_importance": assessment["contextual_importance"],
                "curiosity": assessment["state"]["curiosity"],
                "confidence_state": assessment["state"]["confidence"],
                "mood": assessment["state"]["mood"],
                "energy": assessment["state"]["energy"],
                "intentions": assessment["intentions"],
                "question": perception["question"],
                "greeting": perception["greeting"],
                "silence_request": perception["silence_request"],
                "reflective_request": perception["reflective_request"],
                "clarify_request": perception["clarify_request"],
                "recall_request": perception["recall_request"],
                "ambiguous_reference": perception["ambiguous_reference"],
                "short_fragment": perception["short_fragment"],
                "user_specific": perception["user_specific"],
                "history_turns": perception["history_turns"],
                "has_previous_user": perception["has_previous_user"],
                "has_previous_athena": perception["has_previous_athena"],
            },
            "confidence": _round(confidence, 4),
            "supporting_context": supporting_context,
            "missing_information": assessment["missing_information"],
            "language_needed": bool(language_needed),
            "expression_style": style,
            "purpose": reason,
            "meaning": perception["message"],
            "policy_version": POLICY_VERSION,
            "created_at": datetime.now().isoformat(),
        }
        return decision

    def state_values(self, state):
        if state is None:
            values = {}
        elif isinstance(state, dict):
            values = state
        else:
            values = getattr(state, "state", {}) or {}
        return {
            "curiosity": clamp(float(values.get("curiosity", 0.5))),
            "confidence": clamp(float(values.get("confidence", 0.5))),
            "mood": clamp(float(values.get("mood", 0.5))),
            "energy": clamp(float(values.get("energy", 1.0))),
        }

    # ------------------------------------------------------------------
    # Decision validation (separate from language quality)
    # ------------------------------------------------------------------
    def validate_decision(self, decision):
        issues = []
        if not isinstance(decision, dict):
            return {"valid": False, "issues": ["Decision must be a dictionary."]}

        required = (
            "action", "reason", "signals", "confidence", "supporting_context",
            "missing_information", "language_needed"
        )
        for key in required:
            if key not in decision:
                issues.append(f"Missing field: {key}.")

        action = decision.get("action")
        if action not in self.actions:
            issues.append(f"Unknown action: {action!r}.")
        if not isinstance(decision.get("reason"), str) or not decision.get("reason", "").strip():
            issues.append("Reason must be a non-empty string.")
        confidence = decision.get("confidence")
        if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
            issues.append("Confidence must be a number between 0 and 1.")
        if not isinstance(decision.get("signals"), dict):
            issues.append("Signals must be a dictionary.")
        if not isinstance(decision.get("supporting_context"), dict):
            issues.append("Supporting context must be a dictionary.")
        if not isinstance(decision.get("missing_information"), list):
            issues.append("Missing information must be a list.")
        if not isinstance(decision.get("language_needed"), bool):
            issues.append("Language-needed flag must be a boolean.")
        if action == "SILENCE" and decision.get("language_needed"):
            issues.append("SILENCE must not require language generation.")

        return {"valid": not issues, "issues": issues}

    # ------------------------------------------------------------------
    # Stage 5: Evaluation of language against the decision
    # ------------------------------------------------------------------
    def evaluate(self, decision, output, evidence=None, generation_error=None):
        validation = self.validate_decision(decision)
        action = decision.get("action") if isinstance(decision, dict) else None
        language_needed = bool(decision.get("language_needed")) if isinstance(decision, dict) else False
        text = "" if output is None else str(output).strip()
        lower = text.lower()

        checks = {
            "decision_valid": validation["valid"],
            "generation": True,
            "action_compliance": True,
            "silence_compliance": True,
            "no_unnecessary_questions": True,
            "grounding": True,
            "no_invented_detail": True,
            "no_invented_memory": True,
            "no_contradiction": True,
        }
        violations = []
        reasons = []

        if generation_error:
            checks["generation"] = False
            violations.append("generation_failed")
            reasons.append(f"Language generation failed: {generation_error}")

        if not validation["valid"]:
            reasons.append("Decision structure is invalid.")

        if action == "SILENCE" or not language_needed:
            if generation_error and language_needed:
                pass
            if text:
                checks["silence_compliance"] = False
                checks["action_compliance"] = False
                violation = "silence_violation" if action == "SILENCE" else "unauthorized_speech"
                violations.append(violation)
                reasons.append(
                    f"Action {action} did not authorize spoken output, but output was produced."
                )
            elif not violations:
                reasons.append("No spoken output is required for this decision.")
        elif generation_error or not text:
            checks["generation"] = False
            violation = "generation_failed" if generation_error else "empty_output"
            if violation not in violations:
                violations.append(violation)
                reasons.append("No usable language output was produced.")
        else:
            question_count = text.count("?")
            if action == "ASK":
                if question_count == 0:
                    checks["action_compliance"] = False
                    violations.append("action_mismatch")
                    reasons.append("The selected action was ASK, but the output is not a question.")
                elif question_count > 1:
                    checks["no_unnecessary_questions"] = False
                    violations.append("multiple_questions")
                    reasons.append("ASK must produce one focused question.")
            else:
                if question_count > 0:
                    checks["no_unnecessary_questions"] = False
                    violations.append("unnecessary_question")
                    reasons.append(
                        f"The selected action was {action}, so the output must not ask questions."
                    )

            disclaimer = _has_any(lower, DISCLAIMER_PHRASES)
            evidence_sentences, allowed_text = self._collect_evidence(decision, evidence)
            allowed_words = words(allowed_text)
            allowed_lower = match_text(allowed_text)
            output_content = content_words(text)
            evidence_content = set()
            for sentence in evidence_sentences:
                evidence_content.update(content_words(sentence))

            if not disclaimer:
                output_numbers = set(NUMBER_RE.findall(text))
                allowed_numbers = set(NUMBER_RE.findall(allowed_text))
                new_numbers = output_numbers - allowed_numbers
                output_files = set(FILE_RE.findall(lower))
                allowed_files = set(FILE_RE.findall(allowed_lower))
                new_files = output_files - allowed_files
                if new_numbers or new_files:
                    checks["no_invented_detail"] = False
                    violations.append("invented_detail")
                    reasons.append("The output contains details that are not in the supplied evidence.")

                if MEMORY_CLAIM_RE.search(text):
                    has_memory_evidence = bool(
                        decision.get("signals", {}).get("evidence_count", 0) > 0
                        or decision.get("signals", {}).get("has_previous_user")
                    )
                    if not has_memory_evidence:
                        checks["no_invented_memory"] = False
                        violations.append("invented_memory")
                        reasons.append("The output claims recalled information with no memory evidence.")

                for sentence in evidence_sentences:
                    sentence_words = content_words(sentence)
                    if len(sentence_words) < 3:
                        continue
                    overlap = len(output_content & sentence_words) / len(sentence_words)
                    if overlap >= 0.5:
                        output_neg = bool(words(text) & NEGATIONS)
                        evidence_neg = bool(words(sentence) & NEGATIONS)
                        if output_neg != evidence_neg:
                            checks["no_contradiction"] = False
                            violations.append("contradicts_evidence")
                            reasons.append("The output contradicts supplied evidence.")
                            break

                if len(output_content) >= 2 and not (output_content & allowed_words):
                    checks["grounding"] = False
                    violations.append("unsupported_content")
                    reasons.append("The output is not grounded in the supplied evidence or message.")
                elif (
                    action in ("RESPOND", "INVESTIGATE")
                    and evidence_content
                    and len(output_content) >= 3
                    and not (output_content & evidence_content)
                ):
                    checks["grounding"] = False
                    violations.append("unsupported_content")
                    reasons.append("The output does not use the supplied evidence.")

        accepted = (not violations) and validation["valid"]
        if accepted:
            reason = "Language output follows the decision."
        else:
            reason = " ".join(reasons) or "Language output does not follow the decision."

        result = {
            "accepted": accepted,
            "decision_valid": validation["valid"],
            "decision_issues": validation["issues"],
            "reason": reason,
            "violations": violations,
            "checks": checks,
            "action": action,
            "language_needed": language_needed,
            "language_quality": {
                "empty": not bool(text),
                "word_count": len(words(text)),
                "question_count": text.count("?"),
            },
        }
        return result

    def _collect_evidence(self, decision, evidence):
        items = []
        allowed_parts = []
        if isinstance(decision, dict):
            context = decision.get("supporting_context", {}) or {}
            allowed_parts.append(str(context.get("message", "")))
            for turn in context.get("conversation", []) or []:
                allowed_parts.append(str(turn.get("content", "")))
            base = context.get("evidence", {}) or {}
            items.extend(self._evidence_items(base))

        if isinstance(evidence, dict):
            items.extend(self._evidence_items(evidence))
            for key in ("question",):
                if evidence.get(key):
                    allowed_parts.append(str(evidence[key]))
            for turn in evidence.get("conversation", []) or []:
                if isinstance(turn, dict):
                    allowed_parts.append(str(turn.get("content", "")))
        elif isinstance(evidence, str):
            items.append(evidence)

        seen = set()
        sentences = []
        for item in items:
            text = str(item).strip()
            if text and text not in seen:
                seen.add(text)
                sentences.append(text)
                allowed_parts.append(text)
        return sentences, " \n ".join(allowed_parts)

    def _evidence_items(self, data):
        items = []
        if not isinstance(data, dict):
            if isinstance(data, (list, tuple)):
                for value in data:
                    items.extend(self._evidence_items(value))
            elif data:
                items.append(str(data))
            return items

        knowledge = data.get("self_knowledge")
        if knowledge:
            for item in knowledge:
                if isinstance(item, dict):
                    information = item.get("information")
                    if isinstance(information, (list, dict)):
                        items.append(json.dumps(information, ensure_ascii=False))
                    elif information:
                        items.append(str(information))
                elif item:
                    items.append(str(item))

        memories = data.get("related_memories")
        if memories:
            for memory in memories:
                if isinstance(memory, dict):
                    content = memory.get("content")
                    if content:
                        items.append(str(content))
                elif memory:
                    items.append(str(memory))

        investigation = data.get("investigation")
        if isinstance(investigation, dict):
            for finding in investigation.get("findings", []) or []:
                if isinstance(finding, dict):
                    content = finding.get("content")
                    if content:
                        items.append(str(content))
                elif finding:
                    items.append(str(finding))

        reflection = data.get("reflection")
        if isinstance(reflection, dict):
            for observation in reflection.get("observations", []) or []:
                if observation:
                    items.append(str(observation))

        return items
