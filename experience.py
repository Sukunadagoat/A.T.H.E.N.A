from memory_v2 import AthenaMemory
from memory_judgment import MemoryJudgment
from datetime import datetime


class ExperienceProcessor:
    def __init__(self):
        self.memory = AthenaMemory()
        self.judgment = MemoryJudgment()
        self.judgment.memory = self.memory
        self.experiences = []

    def classify_memory_type(self, content, category):
        text = content.lower()

        procedural_signals = [
            "step by step", "how to", "instructions for",
            "procedure", "workflow", "recipe",
            "first, then", "follow these steps",
            "i learned to", "i can do this by"
        ]

        if any(signal in text for signal in procedural_signals):
            return "procedural"

        if category in ("knowledge", "association", "preference"):
            return "semantic"

        return "episodic"

    def process(self, content, source="conversation"):
        if not content or not content.strip():
            return None

        content = content.strip()

        experience = {
            "content": content,
            "source": source,
            "time": datetime.now().isoformat()
        }

        self.experiences.append(experience)

        evaluation = self.judgment.evaluate(content)

        result = {
            "evaluation": evaluation,
            "memory_id": None
        }

        if evaluation["decision"] == "DISCARD":
            return result

        category = self.classify(content)
        memory_type = self.classify_memory_type(content, category)

        memory_id = self.memory.add_memory(
            content=content,
            category=category,
            source=source,
            memory_type=memory_type
        )

        self.connect_related(content, memory_id)

        result["memory_id"] = memory_id
        return result

    def classify(self, content):
        text = content.lower()

        if any(word in text for word in [
            "i like", "i enjoy", "i prefer", "i dislike"
        ]):
            return "preference"

        if any(word in text for word in [
            "because", "therefore", "means that", "related to"
        ]):
            return "association"

        if any(word in text for word in [
            "learned", "discovered", "research", "found out"
        ]):
            return "knowledge"

        if any(word in text for word in [
            "think", "believe", "realized", "concluded"
        ]):
            return "reflection"

        return "experience"

    def connect_related(self, content, new_id):
        words = set(content.lower().split())

        for existing in self.memory.recall():
            if existing["id"] == new_id:
                continue

            existing_words = set(
                existing["content"].lower().split()
            )

            shared = words.intersection(existing_words)

            if len(shared) >= 2:
                try:
                    self.memory.connect(new_id, existing["id"])
                except ValueError:
                    pass


if __name__ == "__main__":
    processor = ExperienceProcessor()

    print("ATHENA EXPERIENCE PROCESSOR")
    print("1. Record an experience")
    print("2. Exit")

    while True:
        choice = input("> ").strip()

        if choice == "1":
            content = input("Experience: ")
            source = input("Source: ").strip() or "conversation"

            result = processor.process(content, source)

            if result:
                print("Evaluation:", result["evaluation"])

                if result["memory_id"]:
                    print("ATHENA: Experience stored.")
                    print("Memory ID:", result["memory_id"])
                else:
                    print("ATHENA: Experience not stored.")

        elif choice == "2":
            break

        else:
            print("Unknown command.")
