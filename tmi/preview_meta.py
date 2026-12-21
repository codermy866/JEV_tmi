from preview_pixels import paths, rows, np, re, folder
from concurrent.futures import ThreadPoolExecutor


def metadata(i):
    ids = []
    sizes = []
    for s in range(12):
        seq = paths(i, s)
        pairs = [re.search(r"[sS](\d+)[_-](\d+)$", p.stem) for p in seq]
        assert [int(x[2]) for x in pairs] == list(range(1, 11))
        assert len(set(x[1] for x in pairs)) == 1
        ids.append(int(pairs[0][1]))
        sizes.append([p.stat().st_size for p in seq])
    return ids, sizes


if __name__ == "__main__":
    import time

    start = time.perf_counter()
    with ThreadPoolExecutor(10) as ex:
        ids, sizes = map(np.array, zip(*ex.map(metadata, range(len(rows)))))
    print(time.perf_counter() - start, flush=True)
    np.savez(folder / "private_meta.npz", ids=ids, sizes=sizes)
    print(
        ids.min(), ids.max(), np.unique([len(set(x)) for x in ids], return_counts=True)
    )
    print(np.mean(ids == np.arange(1, 13)), np.mean(np.diff(ids, axis=1) == 1))
