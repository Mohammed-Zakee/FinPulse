"""Download Financial PhraseBank v1.0 (CC BY-NC-SA 3.0) into data/.

The dataset is not committed to this repo; it is fetched from the authors'
archive hosted on Hugging Face.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
DEST = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    DEST.mkdir(exist_ok=True)
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in z.namelist():
        if name.endswith((".txt",)) and "__MACOSX" not in name:
            (DEST / Path(name).name).write_bytes(z.read(name))
            print("  saved", Path(name).name)


if __name__ == "__main__":
    main()
