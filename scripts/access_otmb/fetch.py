"""Download CMIP6 ACCESS-ESM1-5 piControl r1i1p1f1 gn files from ESGF into OUT (flat, as climatology.py globs them).

    python fetch.py OUT [--years Y0 Y1] [--list]

--list queries only and prints a summary plus the suggested --years window.
Without --years every time-varying file is fetched; the Ofx files are always fetched.
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NODES = [
    "https://esgf-node.llnl.gov/esg-search/search",
    "https://esgf.ceda.ac.uk/esg-search/search",
    "https://esgf-data.dkrz.de/esg-search/search",
    "https://esgf.nci.org.au/esg-search/search",
]
VARS = {"Omon": "umo vmo mlotst thetao so", "SImon": "siconc", "Amon": "sfcWind rsds rsus", "Ofx": "volcello areacello"}
FACETS = dict(source_id="ACCESS-ESM1-5", experiment_id="piControl", member_id="r1i1p1f1", grid_label="gn")
DEAD = set()  # nodes that failed once this run; not retried per variable
DATES = re.compile(r"_(\d{4})(\d{2})-(\d{4})(\d{2})\.nc$")


def search(params):
    """File hits for params from every index node that answers (one node's index can lack files the origin has)."""
    docs, errs = [], []
    for node in NODES:
        if node in DEAD:
            continue
        try:
            offset = 0
            while True:
                q = dict(params, type="File", distrib="true", latest="true", format="application/solr+json", limit=200, offset=offset)
                with urllib.request.urlopen(f"{node}?{urllib.parse.urlencode(q)}", timeout=30) as r:
                    resp = json.load(r)["response"]
                docs += resp["docs"]
                offset += 200
                if offset >= resp["numFound"]:
                    break
        except Exception as e:  # moved/dead nodes answer with HTML, 404 or time out
            DEAD.add(node)
            errs.append(f"{node}: {e}")
    if not docs:
        raise RuntimeError("no ESGF index node answered: " + "; ".join(errs))
    return docs


def listing():
    """{(var, table): {filename: {size, checksum, type, urls, span}}}; one entry per file, replicas merged."""
    out = {}
    for table, names in VARS.items():
        for var in names.split():
            files = {}
            for d in search(dict(FACETS, table_id=table, variable_id=var)):
                name = Path(d["title"]).name
                assert name not in ("", ".", ".."), f"bad file name from ESGF: {d['title']!r}"
                f = files.setdefault(name, dict(size=d["size"], checksum=d["checksum"][0], type=d["checksum_type"][0].lower(), urls=[]))
                f["urls"] += [u.split("|")[0] for u in d["url"] if u.endswith("|HTTPServer")]
                m = DATES.search(name)
                f["span"] = (int(m[1]) * 12 + int(m[2]) - 1, int(m[3]) * 12 + int(m[4]) - 1) if m else None
            out[var, table] = files
    return out


def full_years(files):
    months = set()
    for f in files.values():
        months |= set(range(f["span"][0], f["span"][1] + 1))
    return {m // 12 for m in months if all(m // 12 * 12 + k in months for k in range(12))}


def suggest(lst, n=30):
    common = None
    for (var, table), files in lst.items():
        if table != "Ofx":
            common = full_years(files) if common is None else common & full_years(files)
    last = max(common)
    if not all(y in common for y in range(last - n + 1, last + 1)):
        raise RuntimeError(f"no {n} consecutive complete years common to all variables")
    return last - n + 1, last


def show(lst):
    for (var, table), files in lst.items():
        gb = sum(f["size"] for f in files.values()) / 1e9
        yrs = "" if table == "Ofx" else f", years {min(f['span'][0] for f in files.values()) // 12}-{max(f['span'][1] for f in files.values()) // 12}"
        print(f"{var:8s} {table:6s} {len(files):4d} files {gb:8.2f} GB{yrs}")
    print(f"total {sum(f['size'] for fs in lst.values() for f in fs.values()) / 1e9:.1f} GB (all years)")
    print("suggested --years %d %d" % suggest(lst))


def digest(path, kind):
    h = hashlib.new(kind)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name, f, out):
    dest = out / name
    if dest.exists() and digest(dest, f["type"]) == f["checksum"]:
        print(f"have {name}")
        return
    part = out / (name + ".part")
    for url in dict.fromkeys(f["urls"]):
        part.unlink(missing_ok=True)
        try:
            for _ in range(50):  # servers cut long transfers silently: resume with Range until the size is complete
                have = part.stat().st_size if part.exists() else 0
                if have >= f["size"]:
                    break
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as fh:
                        while chunk := r.read(1 << 20):
                            fh.write(chunk)
                except OSError as e:
                    print(f"retry {name}: {e}", file=sys.stderr)
            if digest(part, f["type"]) != f["checksum"]:
                raise OSError("checksum mismatch")
            part.rename(dest)
            print(f"ok   {name} ({f['size'] / 1e6:.0f} MB, {f['type']} verified)")
            return
        except Exception as e:
            print(f"fail {url}: {e}", file=sys.stderr)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"all replicas failed for {name}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--years", type=int, nargs=2, metavar=("Y0", "Y1"))
    p.add_argument("--jobs", type=int, default=8, help="parallel downloads")
    p.add_argument("--list", action="store_true", help="print what exists and download nothing")
    a = p.parse_args(argv)
    lst = listing()
    if a.list:
        return show(lst)
    a.out.mkdir(parents=True, exist_ok=True)
    y0, y1 = a.years or (0, 10**6)
    todo = [(n, f) for (_, table), fs in lst.items() for n, f in fs.items()
            if table == "Ofx" or (f["span"][1] // 12 >= y0 and f["span"][0] // 12 <= y1)]
    print(f"{len(todo)} files, {sum(f['size'] for _, f in todo) / 1e9:.1f} GB")
    with ThreadPoolExecutor(a.jobs) as pool:  # each connection is throttled to ~200 kB/s, so go parallel
        for _ in pool.map(lambda nf: download(*nf, a.out), todo):
            pass


if __name__ == "__main__":
    main()
