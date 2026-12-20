"""Download the free official sources into data/raw/web/<today>/, unmodified."""

import datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from usdmxn.web_data import URLS

ROOT = Path(__file__).resolve().parents[1]


def fetch(item: tuple[str, str]) -> tuple[str, bytes]:
    """Download one file."""
    name, url = item
    with urllib.request.urlopen(url, timeout=50) as response:
        return name, response.read()


def main() -> None:
    """Download everything first, so a failure leaves no partial snapshot."""
    with ThreadPoolExecutor(len(URLS)) as pool:
        files = list(pool.map(fetch, URLS.items()))
    folder = ROOT / "data/raw/web" / dt.date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files:
        (folder / name).write_bytes(content)
        print(f"{name}: {len(content):,} bytes")


if __name__ == "__main__":
    main()
