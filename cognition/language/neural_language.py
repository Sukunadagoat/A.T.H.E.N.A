import numpy as np
from pathlib import Path


class NeuralLanguageModel:

    def __init__(self, context_size=8, embedding_size=16, hidden_size=64):
        if min(context_size, embedding_size, hidden_size) <= 0:
            raise ValueError("Model dimensions must be positive.")

        self.context_size = context_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size

        self.chars = []
        self.char_to_id = {}
        self.parameters = {}
        self.trained = False

    def _forward(self, contexts):
        p = self.parameters

        embeddings = p["E"][contexts]
        flat = embeddings.reshape(len(contexts), -1)

        hidden = np.tanh(flat @ p["W1"] + p["b1"])
        logits = hidden @ p["W2"] + p["b2"]

        # Token zero is reserved exclusively for padding.
        logits[:, 0] = -1e9

        logits -= logits.max(axis=1, keepdims=True)

        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)

        return embeddings, flat, hidden, probabilities

    def _make_examples(self, text):
        X, Y = [], []

        for i, target in enumerate(text):
            if target not in self.char_to_id:
                continue

            previous = text[max(0, i - self.context_size):i]

            context = (
                [0] * (self.context_size - len(previous))
                + [self.char_to_id.get(c, 0) for c in previous]
            )

            X.append(context)
            Y.append(self.char_to_id[target])

        if not X:
            raise ValueError("No usable training examples.")

        return np.asarray(X, dtype=np.int32), np.asarray(Y, dtype=np.int32)

    def train(self, text, steps=1000, batch_size=32,
              learning_rate=0.05):

        if not text or not text.strip():
            raise ValueError("Training text cannot be empty.")

        if steps <= 0 or batch_size <= 0 or learning_rate <= 0:
            raise ValueError("Training settings must be positive.")

        self.chars = sorted(set(text))
        self.char_to_id = {
            char: i + 1 for i, char in enumerate(self.chars)
        }

        vocab_size = len(self.chars) + 1
        rng = np.random.default_rng(42)

        E = rng.normal(0, 0.1, (vocab_size, self.embedding_size))
        W1 = rng.normal(
            0, 0.1,
            (self.context_size * self.embedding_size, self.hidden_size)
        )
        b1 = np.zeros(self.hidden_size)

        W2 = rng.normal(0, 0.1, (self.hidden_size, vocab_size))
        b2 = np.zeros(vocab_size)

        X, Y = self._make_examples(text)

        for step in range(steps):
            indices = rng.integers(
                0, len(X), min(batch_size, len(X))
            )

            xb = X[indices]
            yb = Y[indices]

            embeddings = E[xb]
            flat = embeddings.reshape(len(xb), -1)

            hidden = np.tanh(flat @ W1 + b1)
            logits = hidden @ W2 + b2
            logits[:, 0] = -1e9

            logits -= logits.max(axis=1, keepdims=True)

            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)

            loss = -np.log(
                probabilities[np.arange(len(yb)), yb] + 1e-12
            ).mean()

            dlogits = probabilities.copy()
            dlogits[np.arange(len(yb)), yb] -= 1
            dlogits /= len(yb)

            dW2 = hidden.T @ dlogits
            db2 = dlogits.sum(axis=0)

            dhidden = dlogits @ W2.T
            dactivation = dhidden * (1 - hidden ** 2)

            dW1 = flat.T @ dactivation
            db1 = dactivation.sum(axis=0)

            dembeddings = (
                dactivation @ W1.T
            ).reshape(embeddings.shape)

            dE = np.zeros_like(E)
            np.add.at(
                dE,
                xb.reshape(-1),
                dembeddings.reshape(-1, self.embedding_size)
            )

            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1
            E -= learning_rate * dE

            if not np.isfinite(loss):
                raise FloatingPointError("Training loss became invalid.")

            if step % 100 == 0:
                print(f"Step {step} | Training loss: {loss:.4f}")

        self.parameters = {
            "E": E, "W1": W1, "b1": b1,
            "W2": W2, "b2": b2
        }

        self.trained = True
        print("Neural training complete.")

    def evaluate(self, text, batch_size=256):
        if not self.trained:
            raise RuntimeError("Train the model first.")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        X, Y = self._make_examples(text)
        losses = []

        for start in range(0, len(X), batch_size):
            xb = X[start:start + batch_size]
            yb = Y[start:start + batch_size]

            _, _, _, probabilities = self._forward(xb)

            batch_losses = -np.log(
                probabilities[np.arange(len(yb)), yb] + 1e-12
            )

            losses.extend(batch_losses.tolist())

        loss = float(np.mean(losses))

        return {
            "loss": loss,
            "perplexity": float(np.exp(min(loss, 50))),
            "characters_evaluated": len(losses)
        }

    def generate(self, seed="", length=200, temperature=0.8):
        if not self.trained:
            raise RuntimeError("Train the model first.")

        if length < 0 or temperature <= 0:
            raise ValueError("Invalid generation settings.")

        rng = np.random.default_rng()

        if not seed:
            seed = self.chars[rng.integers(len(self.chars))]

        output = seed

        for _ in range(length):
            previous = [
                self.char_to_id.get(c, 0)
                for c in output[-self.context_size:]
            ]

            context = (
                [0] * (self.context_size - len(previous))
                + previous
            )

            xb = np.asarray([context], dtype=np.int32)
            _, _, _, probabilities = self._forward(xb)

            logits = np.log(probabilities[0] + 1e-12)
            logits /= temperature
            logits -= logits.max()

            probabilities = np.exp(logits)
            probabilities /= probabilities.sum()

            next_id = rng.choice(len(probabilities), p=probabilities)

            output += self.chars[next_id - 1]

        return output

    def save(self, filepath):
        if not self.trained:
            raise RuntimeError("Cannot save an untrained model.")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(path.suffix + ".tmp")

        with temporary.open("wb") as file:
            np.savez_compressed(
                file,
                chars=np.asarray(self.chars),
                context_size=self.context_size,
                embedding_size=self.embedding_size,
                hidden_size=self.hidden_size,
                **self.parameters
            )

        temporary.replace(path)

    @classmethod
    def load(cls, filepath):
        with np.load(filepath, allow_pickle=False) as data:
            model = cls(
                int(data["context_size"]),
                int(data["embedding_size"]),
                int(data["hidden_size"])
            )

            model.chars = data["chars"].tolist()
            model.char_to_id = {
                char: i + 1 for i, char in enumerate(model.chars)
            }

            model.parameters = {
                key: data[key].copy()
                for key in ["E", "W1", "b1", "W2", "b2"]
            }

        model.trained = True
        return model
