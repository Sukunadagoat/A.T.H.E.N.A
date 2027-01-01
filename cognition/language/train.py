from pathlib import Path
from bigram import BigramModel


BASE_DIR = Path(__file__).parent
CORPUS_DIR = BASE_DIR / "corpus"
MODEL_PATH = BASE_DIR / "athena_language.json"


def main():
    files = list(CORPUS_DIR.glob("*.txt"))

    if not files:
        print("No training text found!")
        print("Place .txt files inside:", CORPUS_DIR)
        return

    texts = []

    for path in files:
        print("Reading:", path.name)
        texts.append(path.read_text(encoding="utf-8"))

    training_text = "\n".join(texts)

    model = BigramModel()
    model.train(training_text)
    model.save(MODEL_PATH)

    print("\nTraining complete!")
    print("Characters learned:", len(model.transitions))
    print("Model saved:", MODEL_PATH)

    print("\nGenerated sample:")
    print(model.generate(200))


if __name__ == "__main__":
    main()
