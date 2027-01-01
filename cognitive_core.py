from self_model import SelfModel
from language_engine import LanguageEngine


class AthenaCore:
    def __init__(self):
        self.self_model = SelfModel()
        self.language = LanguageEngine()

    def respond(self, message):
        facts = self.self_model.inspect()

        system = (
            "You are the language component of ATHENA. "
            "The following JSON contains verified information "
            "retrieved from ATHENA's actual self-model:\n"
            f"{facts}\n\n"
            "Use these facts when answering questions about ATHENA. "
            "Do not invent capabilities, memories or experiences. "
            "If the information is unavailable, say you don't know. "
            "Speak naturally and avoid unnecessary introductions."
        )

        return self.language.generate(
            [{"role": "user", "content": message}],
            system_prompt=system,
            max_tokens=120,
            context_size=2048
        )


if __name__ == "__main__":
    athena = AthenaCore()
    print("ATHENA COGNITIVE CORE TEST")
    question = input("You: ")
    print("ATHENA:", athena.respond(question))
