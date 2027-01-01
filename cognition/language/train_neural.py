from pathlib import Path
import argparse
from neural_language import NeuralLanguageModel


BASE = Path(__file__).parent
TRAIN_DIR = BASE / "corpus" / "train"
VALID_DIR = BASE / "corpus" / "validation"


def load_text(folder):
    files = sorted(folder.glob("*.txt"))

    if not files:
        raise ValueError(f"No text files found in {folder}")

    texts = []

    for path in files:
        content = path.read_text(encoding="utf-8").strip()
        if content:
            texts.append(content)
            print("Loaded:", path.name)

    if not texts:
        raise ValueError(f"No usable text in {folder}")

    return "\n".join(texts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output", type=str, default="athena_neural.npz")
    args = parser.parse_args()

    print("Loading training data...")
    training_text = load_text(TRAIN_DIR)

    print("\nLoading validation data...")
    validation_text = load_text(VALID_DIR)

    print("\nTraining characters:", len(training_text))
    print("Validation characters:", len(validation_text))

    model = NeuralLanguageModel()

    print(f"\nStarting training: {args.steps} steps")

    model.train(
        training_text,
        steps=args.steps,
        batch_size=32,
        learning_rate=0.05
    )

    print("\nEvaluating on unseen data...")
    results = model.evaluate(validation_text)

    print("Validation loss:", round(results["loss"], 4))
    print("Perplexity:", round(results["perplexity"], 2))
    print("Characters evaluated:", results["characters_evaluated"])

    output_path = BASE / args.output
    model.save(output_path)
    print("\nModel saved:", output_path)

    print("\nGenerated sample:")
    print(model.generate(seed="The ", length=200))


if __name__ == "__main__":
    main()
