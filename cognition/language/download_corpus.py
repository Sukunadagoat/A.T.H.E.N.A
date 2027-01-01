from pathlib import Path
from urllib.request import urlretrieve
import tarfile
import hashlib

BASE = Path(__file__).parent
TRAIN = BASE / "corpus" / "train" / "tatoeba.txt"
VALID = BASE / "corpus" / "validation" / "tatoeba.txt"

URL = "https://downloads.tatoeba.org/exports/sentences_CC0.tar.bz2"
ARCHIVE = BASE / "corpus" / "sentences_CC0.tar.bz2"

TRAIN_LIMIT = 150_000
VALID_LIMIT = 20_000


def main():
    if TRAIN.exists() or VALID.exists():
        raise FileExistsError("Dataset files already exist. Refusing to overwrite.")

    print("Downloading Tatoeba CC0 dataset...")
    urlretrieve(URL, ARCHIVE)

    train_lines = []
    valid_lines = []
    train_size = 0
    valid_size = 0

    print("Extracting English sentences...")

    with tarfile.open(ARCHIVE, "r:bz2") as archive:
        members = [m for m in archive.getmembers() if m.isfile()]

        if not members:
            raise ValueError("Archive contains no files.")

        source = archive.extractfile(members[0])

        if source is None:
            raise ValueError("Could not read dataset.")

        for raw_line in source:
            parts = raw_line.decode("utf-8", errors="replace").rstrip("\n").split("\t")

            if len(parts) < 3:
                continue

            sentence_id, language, sentence = parts[:3]

            if language != "eng":
                continue

            sentence = sentence.strip()

            if not sentence or len(sentence) < 3:
                continue

            bucket = hashlib.sha256(
                sentence_id.encode()
            ).digest()[0] % 10

            if bucket == 0:
                if valid_size + len(sentence) > VALID_LIMIT:
                    continue
                valid_lines.append(sentence)
                valid_size += len(sentence) + 1
            else:
                if train_size + len(sentence) > TRAIN_LIMIT:
                    continue
                train_lines.append(sentence)
                train_size += len(sentence) + 1

            if train_size >= TRAIN_LIMIT and valid_size >= VALID_LIMIT:
                break

    if train_size < 10000 or valid_size < 1000:
        raise ValueError("Not enough English sentences were collected.")

    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    VALID.parent.mkdir(parents=True, exist_ok=True)

    TRAIN.write_text("\n".join(train_lines), encoding="utf-8")
    VALID.write_text("\n".join(valid_lines), encoding="utf-8")

    print("\nDataset ready!")
    print("Training characters:", train_size)
    print("Validation characters:", valid_size)
    print("Training sentences:", len(train_lines))
    print("Validation sentences:", len(valid_lines))
    print("Training file:", TRAIN)
    print("Validation file:", VALID)
    print("\nSource: Tatoeba CC0 1.0")


if __name__ == "__main__":
    main()
