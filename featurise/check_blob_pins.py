#!/usr/bin/env python3
"""Hold fetch.h's af3-any-model table to Hugging Face: every file the same bytes at the one revision as at its `since`.

    python3 featurise/check_blob_pins.py <featurise binary>             # every file and companion
    python3 featurise/check_blob_pins.py <featurise binary> --since=<name>   # which commit a file's current bytes date from

The fetcher (fetch.h) downloads every file from AF3_ANY_MODEL_REVISION and records the file's `since` commit as its
identity in the cache, so a re-pin that leaves a file's bytes alone re-downloads nothing. That is only true while each
file's bytes at the revision ARE its bytes at `since` - which is what this asks, file by file, from each file's LFS
hash (Hugging Face's paths-info API, no download). A file whose bytes changed needs its `since` moved to the commit
that changed it (--since=<name> finds it), and then it is fetched afresh. Standard library only; reads the table from
`featurise dump-tables`, so nothing here parses C++.
"""
import json
import subprocess
import sys
import urllib.request

API = "https://huggingface.co/api/models/sokrypton/af3-any-model"


def get(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def oid(rev, path):
    found = get(f"{API}/paths-info/{rev}", {"paths": [path]})
    if not found:
        return None
    return (found[0].get("lfs") or {}).get("oid") or found[0].get("oid")


def entry_paths(entry):
    return [entry["file"]] + ([entry["companion"]] if entry.get("companion") else [])


def parse_args(argv):
    if not argv:
        sys.exit(__doc__)
    if argv in (["-h"], ["--help"]):
        print(__doc__, end="")
        sys.exit(0)
    binary = argv[0]
    if binary.startswith("-"):
        sys.exit(f"expected <featurise binary> first, got {binary}")
    if len(argv) == 1:
        return binary, None
    if len(argv) > 2:
        sys.exit(f"unexpected arguments: {' '.join(argv[1:])} (expected at most --since=<name>)")
    flag = argv[1]
    if not flag.startswith("--since="):
        sys.exit(f"unknown argument: {flag} (expected --since=<name>)")
    since = flag.split("=", 1)[1]
    if not since or not since.strip():
        sys.exit("missing name in --since=<name>")
    return binary, since


def main(argv=None):
    binary, since = parse_args(sys.argv[1:] if argv is None else argv)
    blobs = json.loads(subprocess.run([binary, "dump-tables"], check=True, capture_output=True, text=True).stdout)["blobs"]
    revision, files = blobs["revision"], blobs["files"]
    if since is not None:
        entry = next((f for f in files if f["name"] == since), None)
        if entry is None:
            sys.exit(f"no file named {since}")
        paths = entry_paths(entry)
        targets = {}
        for path in paths:
            digest = oid(revision, path)
            if digest is None:
                sys.exit(f"{since}: {path} is not in af3-any-model at {revision[:8]}")
            targets[path] = digest
        found = None
        for c in get(f"{API}/commits/{revision}?limit=1000"):   # newest first
            if any(oid(c["id"], path) != targets[path] for path in paths):
                break
            found = c
        if found is None:
            sys.exit(f"{since}: no commit in history of {revision[:8]} matches current bytes for {', '.join(paths)}")
        title = (found.get("title") or "")[:70]
        if len(paths) == 1:
            print(f"{since}: {paths[0]} has had its bytes since {found['id']} ({title})")
        else:
            print(f"{since}: {', '.join(paths)} have had their bytes since {found['id']} ({title})")
        return
    failures, checked = [], 0
    for f in files:
        for path in entry_paths(f):
            at, then = oid(revision, path), oid(f["since"], path)
            checked += 1
            if at is None:
                failures.append(f"{f['name']}: {path} is not in af3-any-model at {revision[:8]}")
            elif at != then:
                failures.append(f"{f['name']}: {path} changed between {f['since'][:8]} and {revision[:8]} - move its since "
                                f"(--since={f['name']}), and it is fetched afresh")
    for line in failures:
        print("FAIL", line)
    if failures:
        sys.exit(f"{len(failures)} of {checked} af3-any-model files are not what the table says")
    print(f"{checked} af3-any-model files ({len(files)} entries): the same bytes at {revision[:8]} as at their since")


if __name__ == "__main__":
    main()
