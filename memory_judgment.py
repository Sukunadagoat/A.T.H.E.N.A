import re
from memory_v2 import AthenaMemory


class MemoryJudgment:
    def __init__(self):
        self.memory = AthenaMemory()

        self.ignored = {
            "the", "and", "that", "this", "with", "from",
            "have", "has", "was", "were", "are", "for",
            "but", "not", "you", "your", "she", "her",
            "they", "them", "what", "when", "where",
            "which", "about", "into", "onto", "their",
            "is", "am", "an", "a", "i", "to", "of"
        }

        self.value_signals = {
            "learned", "discovered", "realized", "because",
            "therefore", "prefer", "enjoy", "like", "dislike",
            "goal", "want", "need", "important", "remember",
            "skill", "method", "found", "understand"
        }

    def words(self, text):
        found = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        return set(found) - self.ignored

    def evaluate(self, content):
        content_words = self.words(content)

        if not content_words:
            return {
                "novelty": 0,
                "relevance": 0,
                "value": 0,
                "score": 0,
                "decision": "DISCARD",
                "reason": "No meaningful information detected."
            }

        existing = self.memory.recall()
        known_words = set()

        for memory in existing:
            known_words.update(self.words(memory["content"]))

        novelty = len(content_words - known_words) / len(content_words)
        relevance = len(content_words & known_words) / len(content_words)

        signals = content_words & self.value_signals
        length_score = min(len(content_words) / 10, 1.0)

        value = min(
            1.0,
            0.15 + len(signals) * 0.15 + length_score * 0.35
        )

        score = (
            novelty * 0.20 +
            relevance * 0.15 +
            value * 0.65
        )

        if len(content_words) < 2:
            score *= 0.25

        duplicate = any(
            content.strip().casefold() == memory["content"].strip().casefold()
            for memory in existing
        )

        if duplicate:
            decision = "DISCARD"
            reason = "Duplicate information already exists."
        elif score >= 0.40:
            decision = "REMEMBER"
            reason = "Potentially useful information detected."
        else:
            decision = "DISCARD"
            reason = "Insufficient informational value."

        return {
            "novelty": round(novelty, 2),
            "relevance": round(relevance, 2),
            "value": round(value, 2),
            "score": round(score, 2),
            "decision": decision,
            "reason": reason
        }


if __name__ == "__main__":
    judgment = MemoryJudgment()

    tests = [
        "I discovered that memory helps ATHENA retain information.",
        "You are ATHENA.",
        "I prefer learning through practical experiments.",
        "I want to build a persistent knowledge system.",
        "Hello."
    ]

    for content in tests:
        print("\nInput:", content)
        for key, value in judgment.evaluate(content).items():
            print(f"{key.capitalize()}: {value}")
