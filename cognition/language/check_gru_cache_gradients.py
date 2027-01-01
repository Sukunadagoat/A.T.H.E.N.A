import numpy as np
from gru_cache_experiment import GRULanguageModel

m = GRULanguageModel(embedding_size=3, hidden_size=4, sequence_length=2)
m.chars = ["a", "b"]
m.char_to_id = {"a": 1, "b": 2}
m._initialize(np.random.default_rng(7))
p = m.parameters

xids = [0, 1]
targets = [1, 2]
h = np.zeros((1, 4))
caches = []
probs = []

for token in xids:
    h, pr, cache = m._step(np.array([token]), h)
    caches.append(cache)
    probs.append(pr)

probs = np.stack(probs, axis=1)
loss = -np.log(probs[0, np.arange(2), targets] + 1e-12).mean()

g = {k: np.zeros_like(v) for k, v in p.items()}
dh_next = np.zeros((1, 4))

for t in reversed(range(2)):
    token, hp, z, r, n, ch = caches[t]
    x = p["E"][token]
    dl = probs[:, t, :].copy()
    dl[0, targets[t]] -= 1
    dl *= 0.5

    g["Wo"] += ch.T @ dl
    g["bo"] += dl.sum(axis=0)
    dh = dl @ p["Wo"].T + dh_next

    dn = dh * (1-z)
    dz = dh * (hp-n)
    dh_prev = dh*z
    dan = dn*(1-n**2)

    g["Wn"] += x.T @ dan
    g["Un"] += (r*hp).T @ dan
    g["bn"] += dan.sum(axis=0)

    drh = dan @ p["Un"].T
    dr = drh*hp
    dh_prev += drh*r
    dar = dr*r*(1-r)

    g["Wr"] += x.T @ dar
    g["Ur"] += hp.T @ dar
    g["br"] += dar.sum(axis=0)
    dh_prev += dar @ p["Ur"].T

    daz = dz*z*(1-z)
    g["Wz"] += x.T @ daz
    g["Uz"] += hp.T @ daz
    g["bz"] += daz.sum(axis=0)
    dh_prev += daz @ p["Uz"].T

    dx = dan @ p["Wn"].T + dar @ p["Wr"].T + daz @ p["Wz"].T
    np.add.at(g["E"], token, dx)
    dh_next = dh_prev

def calculate_loss():
    hidden = np.zeros((1, 4))
    total = 0.0
    for token, target in zip(xids, targets):
        hidden, pr, _ = m._step(np.array([token]), hidden)
        total -= np.log(pr[0, target] + 1e-12)
    return total / 2

checks = {
    "E": (1, 0), "Wz": (0, 0), "Uz": (0, 0),
    "bz": (0,), "Wr": (0, 0), "Ur": (0, 0),
    "br": (0,), "Wn": (0, 0), "Un": (0, 0),
    "bn": (0,), "Wo": (0, 0), "bo": (1,)
}

print("Initial loss:", loss)
errors = []

for key, index in checks.items():
    original = p[key][index]
    eps = 1e-5

    p[key][index] = original + eps
    plus = calculate_loss()

    p[key][index] = original - eps
    minus = calculate_loss()

    p[key][index] = original

    numerical = (plus-minus)/(2*eps)
    analytical = g[key][index]
    error = abs(numerical-analytical) / max(
        1e-8, abs(numerical)+abs(analytical)
    )
    errors.append(error)
    print(f"{key:3} | analytical={analytical:.8f} | numerical={numerical:.8f} | error={error:.3e}")

print("\nMaximum relative error:", max(errors))
print("GRADIENT CHECK:", "PASSED" if max(errors) < 1e-4 else "NEEDS INVESTIGATION")
