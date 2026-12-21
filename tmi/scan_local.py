import os
from study import *
from concurrent.futures import ThreadPoolExecutor
import re


def scan(r):
    count = 0
    for seq in r["oct_sites"].values():
        paths = [
            Path(
                s.replace(
                    os.getenv("JEV_OLD_PREFIX", "/"),
                    os.getenv("JEV_NEW_PREFIX", "/"),
                    1,
                )
            )
            for s in seq
        ]
        assert len(set(paths)) == 10
        for i, p in enumerate(paths):
            assert (
                p.is_file()
                and p.stat().st_size > 0
                and int(re.search(r"[sS](\d+)[_-](\d+)$", p.stem)[2]) == i + 1
            )
            count += 1
    return count


with ThreadPoolExecutor(8) as pool:
    print("existing raw files in frame-number order", sum(pool.map(scan, rows)))
