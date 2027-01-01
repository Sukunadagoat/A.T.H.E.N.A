
import json
import random
from collections import Counter
from pathlib import Path


class BigramModel:
    def __init__(self):
        self.transitions = {}
        self.start_chars = []
        self.trained = False

    def train(self, text):
        if not text or not text.strip():
            raise ValueError("Training text cannot be empty.")

        self.transitions = {}
        self.start_chars = []

        for line in text.splitlines():
            if line.strip():
                self.start_chars.append(line.lstrip()[0])

            for current, following in zip(line, line[1:]):
                if current not in self.transitions:
                    self.transitions[current] = Counter()

                self.transitions[current][following] += 1

        self.trained = True

    def generate(self, length=200, seed=None):
        if not self.trained:
            raise RuntimeError("Train the model before generating text.")

        if length <= 0:
            return ""

        if seed:
            output = seed[:length]
            current = output[-1]
        else:
            current = random.choice(self.start_chars)
            output = current

        for _ in range(length - len(output)):
            options = self.transitions.get(current)

            if not options:
                break

            characters = list(options.keys())
            weights = list(options.values())

            current = random.choices(
                characters, weights=weights, k=1
            )[0]

            output += current

        return output

    def save(self, filepath):
        if not self.trained:
            raise RuntimeError("Cannot save an untrained model.")

        data = {
            "version": 1,
            "transitions": {
                char: dict(counter)
                for char, counter in self.transitions.items()
            },
            "start_chars": self.start_chars
        }

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(path.suffix + ".tmp")

        with temporary.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        temporary.replace(path)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("version") != 1:
            raise ValueError("Unsupported model version.")

        model = cls()

        model.transitions = {
            char: Counter(counter)
            for char, counter in data["transitions"].items()
        }

        model.start_chars = data["start_chars"]

        if not model.start_chars or not model.transitions:
            raise ValueError("Saved model contains no usable training data.")

        model.trained = True
        return model
