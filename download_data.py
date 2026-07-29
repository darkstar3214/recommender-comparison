"""
Downloads and extracts the MovieLens 100k dataset into data/ml-100k/.
Source: GroupLens Research, University of Minnesota.
https://grouplens.org/datasets/movielens/100k/
"""
import os
import urllib.request
import zipfile

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DEST_ZIP = "ml-100k.zip"
DEST_DIR = "data"

def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    if os.path.exists(os.path.join(DEST_DIR, "ml-100k", "u.data")):
        print("Dataset already present, skipping download.")
        return

    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, DEST_ZIP)

    print("Extracting ...")
    with zipfile.ZipFile(DEST_ZIP, "r") as z:
        z.extractall(DEST_DIR)

    os.remove(DEST_ZIP)
    print(f"Done. Data available at {DEST_DIR}/ml-100k/")

if __name__ == "__main__":
    main()
