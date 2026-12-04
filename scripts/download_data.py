"""Download the NYC TLC yellow taxi trip records for January to April 2024 into data/."""
from pathlib import Path
from urllib.request import urlretrieve

DATA = Path(__file__).resolve().parent.parent / "data"
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04"]


def main():
    DATA.mkdir(exist_ok=True)
    for month in MONTHS:
        target = DATA / f"yellow_tripdata_{month}.parquet"
        if target.exists():
            print(f"{target.name} is already downloaded")
            continue
        print(f"Downloading {target.name}", flush=True)
        urlretrieve(URL.format(month=month), target)
        print(f"Saved {target.name} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
