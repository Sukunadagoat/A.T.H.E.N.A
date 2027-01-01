class MemoryEvaluator:

    def evaluate(self, content):
        text = content.lower().strip()

        if not text:
            return False, "There is nothing to remember."

        # Possible personal preferences
        preference_words = [
            "i like", "i dislike", "i prefer",
            "i enjoy", "i hate"
        ]

        # Possible discoveries or useful knowledge
        knowledge_words = [
            "learned", "discovered", "realized",
            "found out", "important", "because"
        ]

        # Possible significant experiences
        experience_words = [
            "happened", "experienced", "failed",
            "succeeded", "created", "built"
        ]

        if any(word in text for word in preference_words):
            return True, "This may reveal a preference worth retaining."

        if any(word in text for word in knowledge_words):
            return True, "This may contain useful knowledge."

        if any(word in text for word in experience_words):
            return True, "This may describe a meaningful experience."

        return False, "I don't currently see a strong reason to retain this."

if __name__ == "__main__":
    evaluator = MemoryEvaluator()

    print("ATHENA MEMORY EVALUATOR")
    print("Enter an experience to evaluate.")
    print("Type 'exit' to quit.")

    while True:
        content = input("\nExperience: ")

        if content.lower().strip() == "exit":
            break

        should_remember, reason = evaluator.evaluate(content)

        print("Decision:", "REMEMBER" if should_remember else "DISCARD")
        print("Reason:", reason)
