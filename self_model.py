import json
from pathlib import Path


class SelfModel:
    def __init__(self):
        self.file = Path(__file__).resolve().parent / "self_model.json"

        if self.file.exists():
            self.data = json.loads(self.file.read_text())
        else:
            self.data = self.initial_model()
            self.save()

    def initial_model(self):
        return {
            "name": "ATHENA",
            "description": "A locally developed AI system.",
            "environment": {
                "platform": "Android",
                "runtime": "Termux",
                "language": "Python"
            },
            "capabilities": {
                "local_language_generation": "working",
                "memory_storage": "experimental",
                "experience_processing": "experimental",
                "internal_state": "experimental",
                "self_inspection": "working",
                "independent_reasoning": "not_integrated",
                "curiosity_system": "not_integrated",
                "learning_from_conversations": "not_integrated"
            },
            "architecture": {
                "language_engine": "Qwen2.5-0.5B-Instruct",
                "inference_runtime": "llama.cpp",
                "memory_modules": [
                    "memory.py",
                    "memory_v2.py"
                ],
                "other_modules": [
                    "experience.py",
                    "state.py",
                    "brain.py",
                    "learning.py"
                ]
            },
            "limitations": [
                "The language engine is a pretrained model.",
                "Memory modules are not yet integrated.",
                "The original neural network only performs a small classification task.",
                "The Q-learning experiment only handles toy navigation.",
                "The cognitive architecture is still under development."
            ],
            "unknowns": [
                "Future capabilities",
                "How the integrated learning system will develop"
            ]
        }

    def save(self):
        self.file.write_text(
            json.dumps(self.data, indent=4, ensure_ascii=False)
        )

    def inspect(self):
        return json.dumps(self.data, indent=4, ensure_ascii=False)


    def query(self, section):
        parts = section.split(".")
        current = self.data

        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None

        return current

    def get_capabilities(self):
        return self.data["capabilities"]


if __name__ == "__main__":
    model = SelfModel()
    print("ATHENA SELF-MODEL")
    print(model.inspect())
