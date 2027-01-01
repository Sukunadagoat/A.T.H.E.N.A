import time
import numpy as np
from gru_language import GRULanguageModel

m = GRULanguageModel()
m.chars = list("abcdefghij")
m._initialize(np.random.default_rng(42))
p = m.parameters

Wg = np.concatenate([p["Wz"], p["Wr"], p["Wn"]], axis=1)
Ug = np.concatenate([p["Uz"], p["Ur"]], axis=1)

def fused(token_ids, hidden):
    x = p["E"][token_ids]

    input_gates = x @ Wg
    recurrent_gates = hidden @ Ug

    iz, ir, _ = np.split(input_gates, 3, axis=-1)
    hz, hr = np.split(recurrent_gates, 2, axis=-1)

    z = m._sigmoid(iz + hz + p["bz"])
    r = m._sigmoid(ir + hr + p["br"])

    candidate = np.tanh(
        input_gates[:, 128:] +
        (r * hidden) @ p["Un"] +
        p["bn"]
    )

    new_hidden = (1 - z) * candidate + z * hidden
    logits = new_hidden @ p["Wo"] + p["bo"]
    probabilities = m._softmax(logits)

    return new_hidden, probabilities

rng = np.random.default_rng(7)
tokens = rng.integers(0, len(m.chars) + 1, 16)
hidden = rng.normal(size=(16, 64))

original = m._step(tokens, hidden)
optimized = fused(tokens, hidden)

print("Hidden difference:",
      np.max(np.abs(original[0] - optimized[0])))
print("Probability difference:",
      np.max(np.abs(original[1] - optimized[1])))

for name, function in [
    ("Original", lambda: m._step(tokens, hidden)),
    ("Fused", lambda: fused(tokens, hidden))
]:
    start = time.perf_counter()
    for _ in range(2000):
        function()
    elapsed = time.perf_counter() - start
    print(name, "time:", round(elapsed, 4), "seconds")
