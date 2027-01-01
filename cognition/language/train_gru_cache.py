from pathlib import Path
import argparse
from gru_cache_experiment import GRULanguageModel

BASE = Path(__file__).parent
TRAIN_DIR = BASE / "corpus" / "train"
VALID_DIR = BASE / "corpus" / "validation"


def load_text(folder):
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise ValueError(f"No text files in {folder}")

    texts = [
        p.read_text(encoding="utf-8").strip()
        for p in files
    ]
    texts = [t for t in texts if t]

    if not texts:
        raise ValueError(f"No usable text in {folder}")

    return "\n".join(texts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output", default="athena_gru.npz")
    args = parser.parse_args()

    train = load_text(TRAIN_DIR)
    validation = load_text(VALID_DIR)

    print("Training characters:", len(train))
    print("Validation characters:", len(validation))

    model = GRULanguageModel()

    print(f"\nStarting GRU training: {args.steps} steps")

    model.train(
        train,
        steps=args.steps,
        batch_size=16,
        learning_rate=0.01
    )

    print("\nEvaluating on unseen data...")
    results = model.evaluate(validation)

    print("Validation loss:", round(results["loss"], 4))
    print("Perplexity:", round(results["perplexity"], 2))
    print("Characters evaluated:", results["characters_evaluated"])

    output = BASE / args.output
    model.save(output)
    print("\nGRU checkpoint saved:", output)

    print("\nGenerated sample:")
    print(model.generate(seed="The ", length=200))


if __name__ == "__main__":
    main()
