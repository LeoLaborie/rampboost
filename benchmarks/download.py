"""Download the PMLB tables of datasets.csv into data/ and check them. Tables already there are kept."""

import csv
import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# One commit of PMLB, so the tables never change.
URL = (
    "https://media.githubusercontent.com/media/EpistasisLab/pmlb/"
    "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68/datasets/{name}/{name}.tsv.gz"
)


def main():
    (HERE / "data").mkdir(exist_ok=True)
    with open(HERE / "datasets.csv", newline="") as file:
        datasets = list(csv.DictReader(file))
    for dataset in datasets:
        path = HERE / "data" / f"{dataset['name']}.tsv.gz"
        if path.exists() and sha256(path.read_bytes()) == dataset["sha256"]:
            continue
        name = urllib.parse.quote(dataset["name"], safe="")  # one name holds a "+"
        with urllib.request.urlopen(URL.format(name=name), timeout=60) as answer:
            content = answer.read()
        if sha256(content) != dataset["sha256"]:
            sys.exit(f"{dataset['name']}: the file is not the expected one, nothing was saved.")
        path.write_bytes(content)
        print("downloaded", dataset["name"])
    print(f"{len(datasets)} tables in {HERE / 'data'}")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


if __name__ == "__main__":
    main()
