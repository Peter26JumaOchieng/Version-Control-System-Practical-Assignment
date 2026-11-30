from pathlib import Path
import hashlib
import shutil
import time
import urllib.request

DATA_URL = ("https://data.mendeley.com/public-files/datasets/8gx2fvg2k6/files/"
            "72784be5-36d3-44fe-b75d-0edbf1999f65/file_downloaded")
DATA_SHA256 = "fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "DataCoSupplyChainDataset.csv"
PAGE_URL = "https://data.mendeley.com/datasets/8gx2fvg2k6/5"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def _download(target):
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out)


def get_dataset(attempts=3):
    """Return the dataset path, downloading it from Mendeley Data on first use."""
    if DATA_PATH.exists():
        return DATA_PATH
    DATA_PATH.parent.mkdir(exist_ok=True)
    tmp = DATA_PATH.with_suffix(".part")
    for attempt in range(1, attempts + 1):
        print(f"Downloading dataset (96 MB), attempt {attempt} of {attempts}...")
        try:
            _download(tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() == DATA_SHA256:
                tmp.rename(DATA_PATH)
                return DATA_PATH
        except OSError:
            pass
        tmp.unlink(missing_ok=True)
        if attempt < attempts:
            time.sleep(5)
    raise RuntimeError(
        f"Could not download the dataset. Download DataCoSupplyChainDataset.csv "
        f"from {PAGE_URL} in your browser and put it in {DATA_PATH.parent}"
    )


if __name__ == "__main__":
    print(get_dataset())