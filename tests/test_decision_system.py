import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cognitive_session import CognitiveSession
from decision_engine import DecisionEngine
from state import AthenaState


DEFAULT_STATE = {
    "curiosity": 0.5,
    "confidence": 0.5,
    "mood": 0.5,
    "energy": 1.0,
}


def decision_without_time(decision):
    copy = dict(decision)
    copy.pop("created_at", None)
    return copy


class FakeModel:
    def __init__(self):
        self.data = {
            "capabilities.memory_storage": "experimental",
            "architecture.memory_modules": ["memory.py", "memory_v2.py"],
        }

    def query(self, section):
        return self.data.get(section)


class FakeRetrieval:
    def __init__(self, knowledge=None, triggers=None, legacy=None):
        self.knowledge = list(knowledge or [])
        self.triggers = [t.casefold() for t in (triggers or [])]
        self.model = FakeModel()
        self.memory = SimpleNamespace(memories=list(legacy or []))

    def normalize(self, text):
        return re.findall(r"[a-z0-9']+", text.casefold())

    def retrieve(self, question):
        lowered = question.casefold()
        if self.knowledge and (
            not self.triggers or any(t in lowered for t in self.triggers)
        ):
            return list(self.knowledge)
        return []


class FakeMemory:
    def __init__(self, memories=None):
        self.memories = list(memories or [])

    def search(self, token):
        token = token.lower()
        return [
            memory for memory in self.memories
            if token in memory.get("content", "").lower()
        ]


class FakeExperience:
    def __init__(self, memories=None):
        self.memory = FakeMemory(memories)
        self.processed = []

    def process(self, content, source="conversation"):
        self.processed.append({"content": content, "source": source})
        return {
            "evaluation": {"decision": "DISCARD", "reason": "test"},
            "memory_id": None,
        }


class FakeContext:
    def __init__(self, history=None):
        self.history = list(history or [])
        self.current_topic = None

    def get_history(self):
        return list(self.history)

    def get_topic(self):
        return self.current_topic

    def add(self, role, content, topic=None):
        self.history.append({"role": role, "content": content, "topic": topic})
        if topic is not None:
            self.current_topic = topic


class FakeLanguage:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate(self, messages, system_prompt=None, max_tokens=128,
                 context_size=2048, timeout=180):
        self.calls.append({
            "messages": list(messages),
            "system_prompt": system_prompt,
        })
        if self.error is not None:
            raise self.error
        return self.response


class FakeCore:
    def __init__(self, response=None, error=None):
        self.self_model = None
        self.language = FakeLanguage(response, error)


class DecisionEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = DecisionEngine()

    def decide(self, message, history=None, knowledge=None, memories=None, state=None):
        return self.engine.decide(
            message,
            history or [],
            knowledge or [],
            memories or [],
            state=state or dict(DEFAULT_STATE),
        )

    def test_clear_information_request_with_evidence_is_respond(self):
        knowledge = [{
            "section": "capabilities",
            "information": "Local language generation works. Memory storage is experimental.",
        }]
        decision = self.decide("What can you do?", knowledge=knowledge)
        self.assertEqual(decision["action"], "RESPOND")
        self.assertTrue(decision["language_needed"])
        self.assertTrue(self.engine.validate_decision(decision)["valid"])
        self.assertIn("signals", decision)
        self.assertIn("supporting_context", decision)
        self.assertIn("missing_information", decision)
        for key in ("curiosity", "confidence_state", "mood", "energy"):
            self.assertIn(key, decision["signals"])

    def test_clear_request_with_relevant_memory_is_respond(self):
        memories = [{"content": "My project is called ATHENA and uses Python."}]
        decision = self.decide("What is my project name?", memories=memories)
        self.assertEqual(decision["action"], "RESPOND")

    def test_general_question_without_evidence_investigates(self):
        decision = self.decide("Why does the atom exist?")
        self.assertEqual(decision["action"], "INVESTIGATE")
        self.assertTrue(decision["language_needed"])
        self.assertTrue(decision["missing_information"])

    def test_explicit_silence_overrides_other_signals(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        decision = self.decide("Don't respond. What can you do?", knowledge=knowledge)
        self.assertEqual(decision["action"], "SILENCE")
        self.assertFalse(decision["language_needed"])
        self.assertGreater(decision["confidence"], 0.7)
        self.assertTrue(self.engine.validate_decision(decision)["valid"])

    def test_ambiguous_reference_and_short_fragment_ask(self):
        self.assertEqual(self.decide("What is that?")["action"], "ASK")
        self.assertEqual(self.decide("memory")["action"], "ASK")

    def test_missing_information_for_recall_without_history_asks(self):
        decision = self.decide("Do you remember what I just told you?")
        self.assertEqual(decision["action"], "ASK")
        self.assertTrue(any("recall" in item.lower() for item in decision["missing_information"]))

    def test_request_for_clarification_depends_on_context(self):
        without_context = self.decide("What do you mean?")
        self.assertEqual(without_context["action"], "ASK")
        with_context = self.decide(
            "What do you mean?",
            history=[{"role": "athena", "content": "Memory is stored in two files."}],
        )
        self.assertEqual(with_context["action"], "RESPOND")

    def test_user_specific_missing_information_asks(self):
        decision = self.decide("What is my favorite color?")
        self.assertEqual(decision["action"], "ASK")
        self.assertTrue(decision["language_needed"])

    def test_explicit_request_for_reflection_is_reflect(self):
        decision = self.decide("What do you think about memory and identity?")
        self.assertEqual(decision["action"], "REFLECT")
        self.assertTrue(decision["language_needed"])

    def test_internal_reflection_can_be_private_or_authorized(self):
        message = "I noticed a conflict in the memory design."
        private = self.decide(message, state={**DEFAULT_STATE, "curiosity": 0.5})
        self.assertEqual(private["action"], "REFLECT")
        self.assertFalse(private["language_needed"])
        shared = self.decide(message, state={**DEFAULT_STATE, "curiosity": 0.8})
        self.assertEqual(shared["action"], "REFLECT")
        self.assertTrue(shared["language_needed"])

    def test_explicit_investigation_request(self):
        decision = self.decide("Look into how memory works.")
        self.assertEqual(decision["action"], "INVESTIGATE")

    def test_low_confidence_state_lowers_decision_confidence(self):
        message = "Why is the storage model complex?"
        low = self.decide(message, state={**DEFAULT_STATE, "confidence": 0.1})
        high = self.decide(message, state={**DEFAULT_STATE, "confidence": 0.9})
        self.assertEqual(low["action"], "INVESTIGATE")
        self.assertEqual(high["action"], "INVESTIGATE")
        self.assertLess(low["confidence"], high["confidence"])
        self.assertLess(low["confidence"], 0.75)

    def test_conflicting_contextual_signals_give_low_confidence(self):
        decision = self.decide("What do you think about memory and identity?")
        self.assertEqual(decision["action"], "REFLECT")
        self.assertLess(decision["confidence"], 0.6)
        scores = decision["signals"]["action_scores"]
        self.assertGreater(scores["REFLECT"], 0)
        self.assertGreater(scores["INVESTIGATE"], 0)

    def test_energy_is_read_and_affects_silence(self):
        message = "I like green apples."
        tired = self.decide(message, state={**DEFAULT_STATE, "energy": 0.1})
        awake = self.decide(message, state={**DEFAULT_STATE, "energy": 1.0})
        self.assertEqual(tired["action"], "SILENCE")
        self.assertFalse(tired["language_needed"])
        self.assertEqual(awake["action"], "RESPOND")
        self.assertAlmostEqual(tired["signals"]["energy"], 0.1)

    def test_mood_is_read_and_sets_expression_style(self):
        calm = self.decide("I like green apples.", state={**DEFAULT_STATE, "mood": 0.1})
        happy = self.decide("I like green apples.", state={**DEFAULT_STATE, "mood": 0.9})
        self.assertEqual(calm["expression_style"], "restrained")
        self.assertEqual(happy["expression_style"], "expressive")

    def test_decision_repeatability(self):
        knowledge = [{"section": "capabilities", "information": "Memory storage is experimental."}]
        first = self.decide("What can you do?", knowledge=knowledge)
        second = self.decide("What can you do?", knowledge=knowledge)
        self.assertEqual(decision_without_time(first), decision_without_time(second))

    def test_decision_validation_rejects_bad_structure(self):
        result = self.engine.validate_decision({"action": "RESPOND"})
        self.assertFalse(result["valid"])
        self.assertTrue(result["issues"])

    def test_new_action_can_be_registered(self):
        engine = DecisionEngine()
        engine.register_action(
            "CUSTOM",
            lambda p, a, s: {"score": 99.0, "reason": "Custom test action.", "language_needed": True},
        )
        decision = engine.decide("Hello", [], [], [], state=dict(DEFAULT_STATE))
        self.assertEqual(decision["action"], "CUSTOM")
        self.assertTrue(engine.validate_decision(decision)["valid"])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.engine = DecisionEngine()
        self.state = dict(DEFAULT_STATE)

    def decision(self, message, knowledge=None, memories=None, history=None):
        return self.engine.decide(
            message, history or [], knowledge or [], memories or [], state=self.state
        )

    def test_silence_violation_is_rejected(self):
        decision = self.decision("Stay silent.")
        self.assertEqual(decision["action"], "SILENCE")
        ok = self.engine.evaluate(decision, None)
        self.assertTrue(ok["accepted"])
        violation = self.engine.evaluate(decision, "Sure, I will answer.")
        self.assertFalse(violation["accepted"])
        self.assertIn("silence_violation", violation["violations"])

    def test_internal_reflection_rejects_unauthorized_speech(self):
        decision = self.decide_with_state(
            "I noticed a conflict in the memory design.",
            state={**DEFAULT_STATE, "curiosity": 0.5},
        )
        self.assertFalse(decision["language_needed"])
        result = self.engine.evaluate(decision, "I will say this out loud.")
        self.assertFalse(result["accepted"])
        self.assertIn("unauthorized_speech", result["violations"])

    def decide_with_state(self, message, state, knowledge=None, memories=None):
        return self.engine.decide(message, [], knowledge or [], memories or [], state=state)

    def test_ask_requires_a_question(self):
        decision = self.decision("What is my favorite color?")
        self.assertEqual(decision["action"], "ASK")
        bad = self.engine.evaluate(decision, "Your favorite color is blue.")
        self.assertFalse(bad["accepted"])
        self.assertIn("action_mismatch", bad["violations"])
        good = self.engine.evaluate(decision, "What is your favorite color?")
        self.assertTrue(good["accepted"], good["reason"])

    def test_non_ask_rejects_unnecessary_question(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        decision = self.decision("What can you do?", knowledge=knowledge)
        self.assertEqual(decision["action"], "RESPOND")
        result = self.engine.evaluate(decision, "What do you mean?")
        self.assertFalse(result["accepted"])
        self.assertIn("unnecessary_question", result["violations"])

    def test_invented_detail_and_unsupported_content_are_rejected(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        decision = self.decision("What can you do?", knowledge=knowledge)
        invented = self.engine.evaluate(
            decision, "The capital of France is Paris and the value is 42."
        )
        self.assertFalse(invented["accepted"])
        self.assertIn("invented_detail", invented["violations"])
        unsupported = self.engine.evaluate(decision, "Bananas grow on Mars.")
        self.assertFalse(unsupported["accepted"])
        self.assertIn("unsupported_content", unsupported["violations"])

    def test_contradiction_with_evidence_is_rejected(self):
        knowledge = [{
            "section": "architecture",
            "information": "ATHENA uses two separate memory files.",
        }]
        decision = self.decision("What files does ATHENA use?", knowledge=knowledge)
        result = self.engine.evaluate(
            decision, "ATHENA does not use two separate memory files."
        )
        self.assertFalse(result["accepted"])
        self.assertIn("contradicts_evidence", result["violations"])

    def test_invented_memory_claim_is_rejected(self):
        decision = self.decision("The sky is blue.")
        self.assertEqual(decision["action"], "RESPOND")
        result = self.engine.evaluate(
            decision, "I remember you told me the sky is blue."
        )
        self.assertFalse(result["accepted"])
        self.assertIn("invented_memory", result["violations"])

    def test_generation_failure_keeps_decision_valid(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        decision = self.decision("What can you do?", knowledge=knowledge)
        result = self.engine.evaluate(decision, None, generation_error="timeout")
        self.assertTrue(result["decision_valid"])
        self.assertFalse(result["accepted"])
        self.assertIn("generation_failed", result["violations"])

    def test_empty_output_is_rejected_but_decision_stays_valid(self):
        decision = self.decision("What is my favorite color?")
        result = self.engine.evaluate(decision, "   ")
        self.assertTrue(result["decision_valid"])
        self.assertFalse(result["accepted"])
        self.assertIn("empty_output", result["violations"])

    def test_compliant_output_is_accepted(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        decision = self.decision("What can you do?", knowledge=knowledge)
        result = self.engine.evaluate(decision, "Local language generation works.")
        self.assertTrue(result["accepted"], result["reason"])


class SessionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.original_cwd = os.getcwd()
        self.tempdir = tempfile.mkdtemp()
        os.chdir(self.tempdir)
        self.state = AthenaState()

    def tearDown(self):
        os.chdir(self.original_cwd)
        shutil.rmtree(self.tempdir, ignore_errors=True)

    def make_session(self, response=None, error=None, knowledge=None,
                     triggers=None, memories=None, legacy=None, history=None,
                     state=None):
        self.state = AthenaState()
        if state:
            self.state.state.update(state)
            self.state.save()
        self.context = FakeContext(history)
        self.retrieval = FakeRetrieval(knowledge, triggers, legacy)
        self.experience = FakeExperience(memories)
        self.core = FakeCore(response, error)
        return CognitiveSession(
            context=self.context,
            retrieval=self.retrieval,
            experience=self.experience,
            state=self.state,
            core=self.core,
        )

    def test_session_silence_never_calls_language(self):
        session = self.make_session(response="This must not be spoken.")
        before = dict(self.state.state)
        result = session.process("Stay silent.")
        self.assertEqual(result["decision"]["action"], "SILENCE")
        self.assertIsNone(result["response"])
        self.assertEqual(self.core.language.calls, [])
        self.assertTrue(result["decision_valid"])
        self.assertTrue(result["language_evaluation"]["accepted"])
        self.assertEqual(len(self.context.get_history()), 1)
        self.assertEqual(self.state.state, before)

    def test_session_low_energy_silence_is_real_state_use(self):
        session = self.make_session(
            response="This must not be spoken.",
            state={**DEFAULT_STATE, "energy": 0.1},
        )
        result = session.process("I like green apples.")
        self.assertEqual(result["decision"]["action"], "SILENCE")
        self.assertIsNone(result["response"])
        self.assertEqual(self.core.language.calls, [])

    def test_session_respond_uses_compliant_language(self):
        knowledge = [{
            "section": "capabilities",
            "information": "Local language generation works. Memory storage is experimental.",
        }]
        session = self.make_session(
            response="Local language generation works and memory storage is experimental.",
            knowledge=knowledge,
            triggers=["what can you do"],
        )
        result = session.process("What can you do?")
        self.assertEqual(result["decision"]["action"], "RESPOND")
        self.assertEqual(result["response_source"], "language_model")
        self.assertEqual(
            result["response"],
            "Local language generation works and memory storage is experimental.",
        )
        self.assertEqual(len(self.core.language.calls), 1)
        prompt = self.core.language.calls[0]["system_prompt"]
        self.assertIn("AUTHORITATIVE ACTION: RESPOND", prompt)
        self.assertTrue(result["language_evaluation"]["accepted"])

    def test_session_model_cannot_override_ask(self):
        session = self.make_session(response="Your favorite color is blue.")
        result = session.process("What is my favorite color?")
        self.assertEqual(result["decision"]["action"], "ASK")
        self.assertEqual(result["response_source"], "fallback")
        self.assertFalse(result["language_evaluation"]["accepted"])
        self.assertIn("action_mismatch", result["language_evaluation"]["violations"])
        self.assertTrue(result["response"].strip().endswith("?"))
        self.assertEqual(result["response"].count("?"), 1)

    def test_session_model_cannot_change_respond_into_question(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        session = self.make_session(
            response="What do you want me to do?",
            knowledge=knowledge,
            triggers=["what can you do"],
        )
        result = session.process("What can you do?")
        self.assertEqual(result["decision"]["action"], "RESPOND")
        self.assertEqual(result["response_source"], "fallback")
        self.assertNotIn("?", result["response"])
        self.assertTrue(result["language_evaluation"]["violations"])

    def test_session_investigate_uses_available_sources(self):
        legacy = [{"information": "The atom is mostly empty space."}]
        session = self.make_session(
            response="I checked my available sources. The atom is mostly empty space.",
            legacy=legacy,
        )
        result = session.process("Why does the atom exist?")
        self.assertEqual(result["decision"]["action"], "INVESTIGATE")
        self.assertIn("investigation", result)
        self.assertTrue(result["investigation"]["findings"])
        sources = result["investigation"]["sources_checked"]
        self.assertIn("memories.json", sources)
        self.assertEqual(result["response_source"], "language_model")
        self.assertTrue(result["language_evaluation"]["accepted"])

    def test_session_investigate_reports_missing_information_honestly(self):
        session = self.make_session(error=RuntimeError("model unavailable"))
        result = session.process("Why does the quantum flux exist?")
        self.assertEqual(result["decision"]["action"], "INVESTIGATE")
        self.assertFalse(result["investigation"]["resolved"])
        self.assertEqual(result["response_source"], "fallback")
        self.assertIn("could not find", result["response"])
        self.assertNotIn("?", result["response"])
        self.assertEqual(result["decision"]["action"], "INVESTIGATE")
        self.assertEqual(result["language_evaluation"]["violations"], ["generation_failed"])

    def test_session_internal_reflection_stays_internal(self):
        session = self.make_session(response="This must not be spoken.")
        result = session.process("I noticed a conflict in the memory design.")
        self.assertEqual(result["decision"]["action"], "REFLECT")
        self.assertFalse(result["decision"]["language_needed"])
        self.assertIsNone(result["response"])
        self.assertEqual(self.core.language.calls, [])
        self.assertEqual(len(session.internal_reflections), 1)
        self.assertFalse(result["reflection"]["authorized_language"])
        self.assertEqual(len(self.experience.processed), 1)
        self.assertEqual(
            self.experience.processed[0]["content"],
            "I noticed a conflict in the memory design.",
        )

    def test_session_reflection_with_explicit_request_speaks(self):
        session = self.make_session(
            response="Memory and identity may be separate ideas."
        )
        result = session.process("What do you think about memory and identity?")
        self.assertEqual(result["decision"]["action"], "REFLECT")
        self.assertTrue(result["decision"]["language_needed"])
        self.assertEqual(result["response_source"], "language_model")
        self.assertTrue(result["reflection"]["authorized_language"])
        self.assertTrue(result["language_evaluation"]["accepted"], result["language_evaluation"]["reason"])

    def test_session_language_failure_recovers_without_changing_decision(self):
        knowledge = [{
            "section": "capabilities",
            "information": "Local language generation works.",
        }]
        session = self.make_session(
            error=RuntimeError("timeout"),
            knowledge=knowledge,
            triggers=["what can you do"],
        )
        result = session.process("What can you do?")
        self.assertEqual(result["decision"]["action"], "RESPOND")
        self.assertTrue(result["decision_valid"])
        self.assertEqual(result["response_source"], "fallback")
        self.assertIn("Local language generation works.", result["response"])
        self.assertFalse(result["language_evaluation"]["accepted"])
        self.assertIn("generation_failed", result["language_evaluation"]["violations"])
        self.assertEqual(result["language_error"], "timeout")

    def test_session_empty_model_output_recovers(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        session = self.make_session(
            response="   ",
            knowledge=knowledge,
            triggers=["what can you do"],
        )
        result = session.process("What can you do?")
        self.assertEqual(result["decision"]["action"], "RESPOND")
        self.assertEqual(result["response_source"], "fallback")
        self.assertIn("empty_output", result["language_evaluation"]["violations"])
        self.assertTrue(result["response"])

    def test_session_preserves_recall_of_previous_message(self):
        history = [
            {"role": "user", "content": "My favorite color is blue."},
            {"role": "athena", "content": "Noted.", "topic": None},
        ]
        session = self.make_session(response="ignored", history=history)
        result = session.process("What did I just tell you?")
        self.assertEqual(result["decision"]["action"], "RESPOND")
        self.assertEqual(result["response_source"], "deterministic")
        self.assertEqual(
            result["response"],
            "Your previous message was: My favorite color is blue.",
        )
        self.assertTrue(result["language_evaluation"]["accepted"], result["language_evaluation"]["reason"])
        self.assertEqual(self.core.language.calls, [])
        roles = [turn["role"] for turn in self.context.get_history()]
        self.assertEqual(roles, ["user", "athena", "user", "athena"])

    def test_session_ask_fallback_on_model_failure(self):
        session = self.make_session(error=RuntimeError("model unavailable"))
        result = session.process("What is my favorite color?")
        self.assertEqual(result["decision"]["action"], "ASK")
        self.assertEqual(result["response_source"], "fallback")
        self.assertTrue(result["response"].strip().endswith("?"))
        self.assertEqual(result["response"].count("?"), 1)

    def test_session_state_update_is_bounded_and_explainable(self):
        knowledge = [{"section": "capabilities", "information": "Local language generation works."}]
        session = self.make_session(
            response="Local language generation works.",
            knowledge=knowledge,
            triggers=["what can you do"],
        )
        before = dict(self.state.state)
        result = session.process("What can you do?")
        self.assertEqual(result["response_source"], "language_model")
        self.assertAlmostEqual(self.state.state["confidence"], before["confidence"] + 0.01, places=6)
        self.assertAlmostEqual(self.state.state["curiosity"], before["curiosity"] - 0.01, places=6)
        self.assertAlmostEqual(self.state.state["energy"], before["energy"] - 0.002, places=6)
        self.assertGreaterEqual(self.state.state["confidence"], 0.0)
        self.assertLessEqual(self.state.state["confidence"], 1.0)

    def test_state_update_clamps_extreme_values(self):
        state = AthenaState()
        state.state.update({"curiosity": 0.99, "confidence": 0.99, "mood": 0.01, "energy": 0.05})
        state.record_outcome(
            action="RESPOND", grounded=True, language_failed=False, language_generated=True
        )
        self.assertLessEqual(state.state["confidence"], 1.0)
        self.assertGreaterEqual(state.state["mood"], 0.0)
        self.assertGreaterEqual(state.state["energy"], 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
