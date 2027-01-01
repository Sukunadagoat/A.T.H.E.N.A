import numpy as np
from pathlib import Path


class GRULanguageModel:

    def __init__(self, embedding_size=24, hidden_size=64,
                 sequence_length=32):

        if min(embedding_size, hidden_size, sequence_length) <= 0:
            raise ValueError("Model dimensions must be positive.")

        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length

        self.chars = []
        self.char_to_id = {}
        self.parameters = {}
        self.trained = False

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _softmax(self, logits):
        logits = logits.copy()
        logits[..., 0] = -1e9
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=-1, keepdims=True)

    def _step(self, token_ids, hidden):
        p = self.parameters
        x = p["E"][token_ids]

        z = self._sigmoid(
            x @ p["Wz"] + hidden @ p["Uz"] + p["bz"]
        )

        r = self._sigmoid(
            x @ p["Wr"] + hidden @ p["Ur"] + p["br"]
        )

        candidate = np.tanh(
            x @ p["Wn"] + (r * hidden) @ p["Un"] + p["bn"]
        )

        new_hidden = (
            (1 - z) * candidate + z * hidden
        )

        logits = new_hidden @ p["Wo"] + p["bo"]
        probabilities = self._softmax(logits)

        cache = (token_ids, hidden, z, r, candidate, new_hidden)

        return new_hidden, probabilities, cache

    def _initialize(self, rng):
        vocab = len(self.chars) + 1
        e = self.embedding_size
        h = self.hidden_size

        def weight(rows, cols):
            return rng.normal(
                0, np.sqrt(2.0 / (rows + cols)), (rows, cols)
            )

        self.parameters = {
            "E": rng.normal(0, 0.1, (vocab, e)),
            "Wz": weight(e, h),
            "Uz": weight(h, h),
            "bz": np.zeros(h),
            "Wr": weight(e, h),
            "Ur": weight(h, h),
            "br": np.zeros(h),
            "Wn": weight(e, h),
            "Un": weight(h, h),
            "bn": np.zeros(h),
            "Wo": weight(h, vocab),
            "bo": np.zeros(vocab)
        }

    def train(self, text, steps=1000, batch_size=16,
              learning_rate=0.01):

        if not text or not text.strip():
            raise ValueError("Training text cannot be empty.")

        if steps <= 0 or batch_size <= 0 or learning_rate <= 0:
            raise ValueError("Training settings must be positive.")

        if len(text) <= self.sequence_length:
            raise ValueError("Training text is too short.")

        self.chars = sorted(set(text))
        self.char_to_id = {
            char: i + 1 for i, char in enumerate(self.chars)
        }

        rng = np.random.default_rng(42)
        self._initialize(rng)

        encoded = np.asarray(
            [self.char_to_id[c] for c in text],
            dtype=np.int32
        )

        p = self.parameters
        e = self.embedding_size
        h = self.hidden_size
        vocab = len(self.chars) + 1
        seq = self.sequence_length

        for step in range(steps):

            starts = rng.integers(
                0, len(encoded) - seq + 1, batch_size
            )

            xb = np.zeros((batch_size, seq), dtype=np.int32)
            yb = np.zeros((batch_size, seq), dtype=np.int32)

            for t in range(seq):
                positions = starts + t
                previous = positions - 1

                valid = previous >= 0
                xb[valid, t] = encoded[previous[valid]]
                yb[:, t] = encoded[positions]

            hidden = np.zeros((batch_size, h))
            caches = []
            probabilities_list = []

            for t in range(seq):
                hidden, probs, cache = self._step(
                    xb[:, t], hidden
                )
                caches.append(cache)
                probabilities_list.append(probs)

            probabilities = np.stack(
                probabilities_list, axis=1
            )

            loss = -np.log(
                probabilities[
                    np.arange(batch_size)[:, None],
                    np.arange(seq)[None, :],
                    yb
                ] + 1e-12
            ).mean()

            grads = {
                key: np.zeros_like(value)
                for key, value in p.items()
            }

            dh_next = np.zeros((batch_size, h))
            scale = 1.0 / (batch_size * seq)

            for t in reversed(range(seq)):
                token_ids, hp, z, r, n, current_h = caches[t]
                x = p["E"][token_ids]

                dlogits = probabilities[:, t, :].copy()
                dlogits[
                    np.arange(batch_size), yb[:, t]
                ] -= 1
                dlogits *= scale

                grads["Wo"] += current_h.T @ dlogits
                grads["bo"] += dlogits.sum(axis=0)

                dh = dlogits @ p["Wo"].T + dh_next

                dn = dh * (1 - z)
                dz = dh * (hp - n)
                dh_prev = dh * z

                dan = dn * (1 - n ** 2)

                grads["Wn"] += x.T @ dan
                grads["Un"] += (r * hp).T @ dan
                grads["bn"] += dan.sum(axis=0)

                drh = dan @ p["Un"].T
                dr = drh * hp
                dh_prev += drh * r

                dar = dr * r * (1 - r)

                grads["Wr"] += x.T @ dar
                grads["Ur"] += hp.T @ dar
                grads["br"] += dar.sum(axis=0)
                dh_prev += dar @ p["Ur"].T

                daz = dz * z * (1 - z)

                grads["Wz"] += x.T @ daz
                grads["Uz"] += hp.T @ daz
                grads["bz"] += daz.sum(axis=0)
                dh_prev += daz @ p["Uz"].T

                dx = (
                    dan @ p["Wn"].T
                    + dar @ p["Wr"].T
                    + daz @ p["Wz"].T
                )

                np.add.at(grads["E"], token_ids, dx)

                dh_next = dh_prev

            if not np.isfinite(loss):
                raise FloatingPointError("Training loss became invalid.")

            # Global gradient clipping.
            norm = np.sqrt(sum(
                np.sum(g * g) for g in grads.values()
            ))

            if not np.isfinite(norm):
                raise FloatingPointError("Invalid gradient.")

            if norm > 1.0:
                factor = 1.0 / norm
                for key in grads:
                    grads[key] *= factor

            for key in p:
                p[key] -= learning_rate * grads[key]

            if step % 100 == 0:
                print(
                    f"Step {step} | Training loss: {loss:.4f}"
                )

        self.trained = True
        print("GRU training complete.")

    def evaluate(self, text):
        if not self.trained:
            raise RuntimeError("Train the model first.")

        hidden = np.zeros((1, self.hidden_size))
        previous_id = 0
        losses = []

        for char in text:
            target_id = self.char_to_id.get(char, 0)

            hidden, probs, _ = self._step(
                np.asarray([previous_id]), hidden
            )

            if target_id != 0:
                losses.append(
                    -np.log(probs[0, target_id] + 1e-12)
                )

            previous_id = target_id

        if not losses:
            raise ValueError("No known validation characters.")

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
        hidden = np.zeros((1, self.hidden_size))
        output = seed

        if seed:
            for char in seed:
                token_id = self.char_to_id.get(char, 0)
                hidden, probs, _ = self._step(
                    np.asarray([token_id]), hidden
                )
        else:
            hidden, probs, _ = self._step(
                np.asarray([0]), hidden
            )

        for _ in range(length):
            logits = np.log(probs[0] + 1e-12)
            logits /= temperature
            logits -= logits.max()

            distribution = np.exp(logits)
            distribution /= distribution.sum()

            next_id = rng.choice(
                len(distribution), p=distribution
            )

            output += self.chars[next_id - 1]

            hidden, probs, _ = self._step(
                np.asarray([next_id]), hidden
            )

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
                embedding_size=self.embedding_size,
                hidden_size=self.hidden_size,
                sequence_length=self.sequence_length,
                **self.parameters
            )

        temporary.replace(path)

    @classmethod
    def load(cls, filepath):
        with np.load(filepath, allow_pickle=False) as data:
            model = cls(
                int(data["embedding_size"]),
                int(data["hidden_size"]),
                int(data["sequence_length"])
            )

            model.chars = data["chars"].tolist()
            model.char_to_id = {
                char: i + 1 for i, char in enumerate(model.chars)
            }

            model.parameters = {
                key: data[key].copy()
                for key in [
                    "E", "Wz", "Uz", "bz",
                    "Wr", "Ur", "br",
                    "Wn", "Un", "bn",
                    "Wo", "bo"
                ]
            }

        model.trained = True
        return model
