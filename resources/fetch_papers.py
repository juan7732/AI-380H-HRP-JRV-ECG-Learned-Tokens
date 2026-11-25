"""Download the project's papers into resources/.

A paper whose license allows redistribution is saved in its folder and can be
committed. Anything else goes to that folder's local-only/, which git ignores.

Run from the repository root:  python3 resources/fetch_papers.py
Uses only the Python standard library.
"""
import re
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
UA = {"User-Agent": "research-paper-fetch/1.0"}

# folder, file key, kind, identifier or URL, and (for direct links) the license stated on the paper's page
PAPERS = [
    ("data-papers", "wagner2020-ptb-xl", "url", "https://www.nature.com/articles/s41597-020-0495-6.pdf",
     "https://creativecommons.org/licenses/by/4.0"),
    ("data-papers", "strodthoff2023-ptb-xl-plus", "url", "https://www.nature.com/articles/s41597-023-02153-8.pdf",
     "https://creativecommons.org/licenses/by/4.0"),
    ("relevant-research", "hwang2025-h-net-dynamic-chunking", "arxiv", "2507.07955"),
    ("relevant-research", "shah2026-dnahnet", "arxiv", "2602.10603"),
    ("relevant-research", "ledneva2026-ldarnet", "arxiv", "2606.04552"),
    ("relevant-research", "pagnoni2024-byte-latent-transformer", "arxiv", "2412.09871"),
    ("relevant-research", "slagle2024-spacebyte", "arxiv", "2404.14408"),
    ("relevant-research", "wang2024-mambabyte", "arxiv", "2401.13660"),
    ("relevant-research", "gu2023-mamba", "arxiv", "2312.00752"),
    ("relevant-research", "strodthoff2020-ptb-xl-benchmark", "arxiv", "2004.13701"),
    ("relevant-research", "tahery2024-heartbert", "arxiv", "2411.11896"),
    ("relevant-research", "mckeen2024-ecg-fm", "arxiv", "2408.05178"),
]

# Licenses that allow a copy to be kept in a public repository, with attribution.
OPEN = ("creativecommons.org/licenses/by", "creativecommons.org/publicdomain/zero")


def get(url, timeout=90):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def arxiv(ident):
    page = get(f"https://arxiv.org/abs/{ident}").decode("utf-8", "ignore")
    m = re.search(r'href="(https?://(?:creativecommons\.org|arxiv\.org/licenses)[^"]+)"', page)
    return f"https://arxiv.org/pdf/{ident}", (m.group(1) if m else "unknown")


def main():
    for folder, key, kind, ident, *stated in PAPERS:
        base = HERE / folder
        local = base / "local-only"
        local.mkdir(parents=True, exist_ok=True)
        try:
            if kind == "arxiv":
                url, lic = arxiv(ident)
            else:
                url, lic = ident, (stated[0] if stated else "not stated; treated as all rights reserved")
            keep = any(tag in lic.lower() for tag in OPEN)
            dest = (base if keep else local) / f"{key}.pdf"
            if (base / f"{key}.pdf").exists() or (local / f"{key}.pdf").exists():
                print(f"have    {folder}/{key} | {lic}")
                continue
            data = get(url, timeout=150)
            if not data.startswith(b"%PDF"):
                print(f"NOT PDF {folder}/{key} | {url}")
                continue
            dest.write_bytes(data)
            print(f"saved   {folder}/{key} | {'tracked' if keep else 'local-only'} | {len(data) // 1024} KB | {lic}")
        except Exception as e:
            print(f"FAILED  {folder}/{key} | {type(e).__name__}: {e}")
        time.sleep(3)  # be polite to the servers


if __name__ == "__main__":
    main()
