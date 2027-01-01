import re
from self_model import SelfModel
from memory import AthenaMemory


class SelfRetrieval:
    def __init__(self):
        self.model = SelfModel()
        self.memory = AthenaMemory()

        self.routes = {
            "capabilities": [
                "capability", "capabilities", "can you",
                "what can you do", "able to do"
            ],
            "architecture": [
                "what are you built with", "architecture", "built with", "modules",
                "components", "how are you built"
            ],
            "limitations": [
                "limitation", "limitations", "cannot",
                "can't do", "unable", "weakness"
            ],
            "environment": [
                "environment", "platform", "runtime",
                "operating system"
            ],
            "unknowns": [
                "unknown", "unknowns", "uncertain",
                "don't know", "future"
            ],
            "description": [
                "who are you", "what are you",
                "describe yourself", "your identity"
            ]
        }

    def normalize(self, text):
        return re.findall(r"[a-z0-9']+", text.casefold())

    def retrieve(self, question):
        tokens = self.normalize(question)
        normalized_question = " ".join(tokens)

        candidates = []

        for section, phrases in self.routes.items():
            for phrase in phrases:
                phrase_tokens = self.normalize(phrase)
                normalized_phrase = " ".join(phrase_tokens)

                if normalized_phrase and (
                    normalized_phrase == normalized_question
                    or f" {normalized_phrase} " in
                    f" {normalized_question} "
                ):
                    candidates.append((
                        len(phrase_tokens),
                        section,
                        self.model.query(section)
                    ))

        matches = []

        if candidates:
            best_score = max(item[0] for item in candidates)

            for score, section, value in candidates:
                if score == best_score and value is not None:
                    matches.append({
                        "section": section,
                        "information": value
                    })

        creator_terms = {"creator", "created", "builder"}

        if creator_terms.intersection(tokens):
            matches.append({
                "section": "creator_memories",
                "information": self.memory.search("creator")
            })

        return matches


if __name__ == "__main__":
    retrieval = SelfRetrieval()

    while True:
        question = input("Question: ")

        if question.casefold() in ("exit", "quit"):
            break

        results = retrieval.retrieve(question)

        if results:
            for result in results:
                print(result)
        else:
            print("No relevant information found.")
