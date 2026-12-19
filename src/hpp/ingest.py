"""Step 1: download the raw sales CSV and verify its checksum."""
import hashlib
import urllib.request

from hpp import config


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> None:
    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    if force or not config.RAW_CSV.exists():
        print(f"Downloading {config.SOURCE_URL}")
        urllib.request.urlretrieve(config.SOURCE_URL, config.RAW_CSV)
    digest = sha256(config.RAW_CSV)
    if digest != config.SOURCE_SHA256:
        raise ValueError(f"Checksum mismatch for {config.RAW_CSV}: {digest}")
    print(f"Raw data OK: {config.RAW_CSV} (sha256 verified)")


if __name__ == "__main__":
    main()
