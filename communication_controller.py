import re

from decision_engine import DecisionEngine


class CommunicationController:
    """Forms communication decisions and evaluates language against them."""

    def __init__(self, state, engine=None):
        self.state = state
        self.engine = engine or DecisionEngine()
        self.last_plan = None
        self.last_evaluation = None
        self.decisions = []
        self.evaluations = []

    def words(self, text):
        return set(re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower()))

    def plan(self, message, history, self_knowledge, memories):
        decision = self.engine.decide(
            message,
            history,
            self_knowledge,
            memories,
            state=self.state,
        )
        self.last_plan = decision
        self.decisions.append(decision)
        return decision

    def evaluate(self, plan, output, evidence=None, generation_error=None):
        result = self.engine.evaluate(
            plan,
            output,
            evidence=evidence,
            generation_error=generation_error,
        )
        self.last_evaluation = result
        self.evaluations.append(result)
        return result

    def validate_decision(self, decision):
        return self.engine.validate_decision(decision)
