from pathlib import Path
import hashlib
import urllib.request

DATA_URL=("https://data.mendeley.com/public-files/datasets/8gx2fvg2k6/files/"
            "72784be5-36d3-44fe-b75d-0edbf1999f65/file_downloaded")
DATA_SHA256="fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6"
DATA_PATH =  Path(__file__).resolve().parent.parent / "data" / "DataCoSupplyChainDataset.csv"

def get_dataset():
    """Return the dataset path, downloading it from Mendeley Data on first use."""
    if DATA_PATH.exists():
        return DATA_PATH
    DATA_PATH.parent.mkdir(exist_ok=True)
    tmp = DATA_PATH.with_suffix(".part")
    urllib.request.urlretrieve(DATA_URL, tmp)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != DATA_SHA256:
        tmp.unlink()
        raise RuntimeError("Download incomplete or corrupted. Run again.")
    tmp.rename(DATA_PATH)
    return DATA_PATH

if __name__ == "__main__":
    print(get_dataset())