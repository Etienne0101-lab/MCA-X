#!/usr/bin/env python3
"""Fetch a BEIR dataset at evaluation time (never committed to the repo).

Usage: python3 scripts/fetch_beir.py scifact ./eval-data/scifact

Datasets keep their own licences — e.g. SciFact is CC BY-NC 2.0, NFCorpus
CC BY-SA 4.0. Check the dataset licence before use; MCA-X does not
redistribute BEIR data. Source: https://github.com/beir-cellar/beir
"""
import io, os, sys, urllib.request, zipfile

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
KNOWN = ("scifact", "nfcorpus", "fiqa", "arguana", "trec-covid", "nq",
         "hotpotqa", "fever", "climate-fever", "dbpedia-entity", "scidocs",
         "quora", "cqadupstack")


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) != 2:
        print(__doc__)
        return 2
    name, dest = argv
    if name not in KNOWN:
        print(f"unknown dataset '{name}'; known: {', '.join(KNOWN)}")
        return 2
    url = BASE.format(name=name)
    print(f"downloading {url} (dataset licence applies; not redistributed)")
    req = urllib.request.Request(url, headers={"User-Agent": "MCA-X-eval-fetch/0.3"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            # strip the leading dataset-name directory, refuse traversal
            parts = [p for p in member.split("/") if p not in ("", ".", "..")]
            if parts and parts[0] == name:
                parts = parts[1:]
            if not parts:
                continue
            target = os.path.join(dest, *parts)
            if member.endswith("/"):
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as out:
                    out.write(src.read())
    print(f"extracted to {dest}: corpus.jsonl, queries.jsonl, qrels/")
    print(f"evaluate: python3 -m mca_x.evaluate --corpus {dest}/corpus.jsonl "
          f"--queries {dest}/queries.jsonl --qrels {dest}/qrels/test.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
