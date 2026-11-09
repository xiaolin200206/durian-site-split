"""Download a pinned Hugging Face dataset snapshot and check every file against the Hub's own hashes.

Used for RDD2022, because the official FigShare / AWS copies return HTTP 403 from our servers.
The snapshot is pinned to one commit, so the bytes cannot change after the pre-registration.

Route (77k files, so per-file /resolve requests would hit the Hub / hf-mirror rate limits):
  * label .txt, data.yaml, README: plain git blobs -> one `git fetch` (LFS skipped), read from the object store
  * images: Xet storage (hf_xet), one token per revision, no per-file /resolve request

    # AutoDL: huggingface.co through the academic proxy, Xet on
    source /etc/network_turbo; unset HF_ENDPOINT HF_HUB_DISABLE_XET
    python fetch_hf.py --probe              # git, Hub API and 3 images
    nohup python fetch_hf.py > fetch_rdd.log 2>&1 &     # rerun the same line to resume
    python fetch_hf.py --verify-only        # re-hash what is on disk

Outputs in --out:
    MANIFEST.tsv   path, size, sha256 of every file (sorted)
    SOURCE.json    repo, revision, endpoint, file count, sha256 of MANIFEST.tsv, images per country prefix
LFS files are checked against their SHA-256, ordinary git files against their git blob id. A file that fails
is deleted, so the next run downloads it again.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "dronefreak/RDD2022"
REVISION = "d597e2962458f7242a72aaa1b7909118d40f5d29"  # commit of 2026-09-16; do not change after locking
PATTERNS = ["data/*", "README.md"]  # Hub patterns: '*' also matches '/'
# Images per country prefix in the official RDD2022 train release (Arya et al. 2022, Fig. 4 table).
RDD2022_TRAIN_COUNTS = {"Japan": 10506, "India": 7706, "Czech": 2829, "Norway": 8161,
                        "United_States": 4805, "China_MotorBike": 1977, "China_Drone": 2401}
IMG_EXT = (".jpg", ".jpeg", ".png")
# Ask for uncompressed bytes: old `brotli` builds crash httpx2's decoder, and the hashes are of the raw files anyway.
HEADERS = {"Accept-Encoding": "identity"}


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def wanted(path):
    return any(fnmatch.fnmatch(path, p) for p in PATTERNS)


def remote_files(repo, rev, cache: Path):
    """{path: {"size", "sha256" (LFS) or "blob_id" (git)}} for the pinned revision; cached on disk."""
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("revision") == rev and d.get("repo") == repo:
            return d["files"]
    from huggingface_hub import HfApi

    api, files = HfApi(), {}
    try:  # one request; the mirror normally forwards ?blobs=true
        info = api.dataset_info(repo, revision=rev, files_metadata=True)
        for s in info.siblings or []:
            lfs = s.lfs
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            files[s.rfilename] = {"size": s.size, "sha256": sha, "blob_id": s.blob_id}
    except Exception as e:  # noqa: BLE001
        print(f"  dataset_info failed ({type(e).__name__}: {e}); trying the tree listing")
    if not files or any(v["size"] is None or (v["sha256"] is None and v["blob_id"] is None) for v in files.values()):
        files = {}
        for f in api.list_repo_tree(repo, recursive=True, revision=rev, repo_type="dataset"):
            if not hasattr(f, "size"):  # folder
                continue
            sha = f.lfs.get("sha256") if f.lfs else None
            files[f.path] = {"size": f.size, "sha256": sha, "blob_id": f.blob_id}
    files = {p: v for p, v in files.items() if wanted(p)}
    if not files:
        die(f"no files matching {PATTERNS} in {repo}@{rev}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"repo": repo, "revision": rev, "files": files}))
    return files


def file_hashes(p: Path):
    """(sha256, git blob sha1) of a local file."""
    n = p.stat().st_size
    h, g = hashlib.sha256(), hashlib.sha1(f"blob {n}\0".encode())
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
            g.update(b)
    return h.hexdigest(), g.hexdigest()


def verify(out: Path, files: dict, workers: int, repair: bool):
    def check(item):
        path, ref = item
        p = out / path
        if not p.exists():
            return path, "missing", None
        if p.stat().st_size != ref["size"]:
            return path, f"size {p.stat().st_size} != {ref['size']}", None
        sha, blob = file_hashes(p)
        if ref["sha256"] and sha != ref["sha256"]:
            return path, "sha256 mismatch", sha
        if not ref["sha256"] and ref["blob_id"] and blob != ref["blob_id"]:
            return path, "git blob mismatch", sha
        return path, "ok", sha

    t0, res = time.time(), []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(check, sorted(files.items())), 1):
            res.append(r)
            if i % 5000 == 0:
                print(f"  verified {i}/{len(files)}")
    bad = [(p, s) for p, s, _ in res if s != "ok"]
    print(f"verified {len(res)} files in {time.time() - t0:.0f}s: {len(res) - len(bad)} ok, {len(bad)} bad")
    for p, s in bad[:20]:
        print(f"  {s:20s} {p}")
    if bad and repair:
        for p, s in bad:
            if s != "missing":
                (out / p).unlink(missing_ok=True)
                meta = out / ".cache" / "huggingface" / "download" / f"{p}.metadata"
                meta.unlink(missing_ok=True)
        print("  bad files deleted; run the same command again to download them")
    return {p: sha for p, s, sha in res if s == "ok"}, bad


def write_manifest(out: Path, files: dict, shas: dict, endpoint: str):
    lines = [f"{p}\t{files[p]['size']}\t{shas[p]}\n" for p in sorted(files)]
    man = out / "MANIFEST.tsv"
    man.write_text("".join(lines))
    per = {}
    for p in files:
        if p.lower().endswith(IMG_EXT) and "/images/" in f"/{p}":
            m = re.fullmatch(r"(.+)_(\d+)", Path(p).stem)
            g = m.group(1) if m else "?"
            per[g] = per.get(g, 0) + 1
    src = {"repo": REPO, "revision": REVISION, "endpoint": endpoint, "patterns": PATTERNS,
           "n_files": len(files), "bytes": sum(v["size"] for v in files.values()),
           "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
           "images_per_prefix": dict(sorted(per.items())),
           "official_train_counts": RDD2022_TRAIN_COUNTS,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "SOURCE.json").write_text(json.dumps(src, indent=2))
    print(f"\n{'prefix':18s} {'here':>6s} {'official':>8s}")
    for g in sorted(set(per) | set(RDD2022_TRAIN_COUNTS)):
        flag = "" if per.get(g, 0) == RDD2022_TRAIN_COUNTS.get(g, -1) else "   <-- differs"
        print(f"{g:18s} {per.get(g, 0):6d} {RDD2022_TRAIN_COUNTS.get(g, 0):8d}{flag}")
    print(f"\nMANIFEST.tsv sha256 = {src['manifest_sha256']}   (put this in the prereg archive line)")


def git_small_files(out: Path, endpoint: str, files: dict):
    """Fetch every plain-git file (the 38k label .txt, data.yaml, README) in one git pack.

    Downloading them one by one costs two /resolve requests per file, which the Hub and hf-mirror rate-limit
    (HTTP 429). Blobs are read straight from the object store, so no LFS pointer files are checked out.
    """
    small = sorted(p for p, v in files.items() if not v["sha256"])
    todo = []
    for p in small:
        q = out / p
        if not (q.exists() and q.stat().st_size == files[p]["size"] and file_hashes(q)[1] == files[p]["blob_id"]):
            todo.append(p)
    print(f"plain-git files: {len(small)} ({len(small) - len(todo)} already here)")
    if not todo:
        return
    gdir = out.parent / f".{out.name}_git"
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    url = f"{endpoint}/datasets/{REPO}"

    def git(*c, **k):
        return subprocess.run(["git", "-C", str(gdir), *c], env=env, check=True, **k)

    if not (gdir / ".git").exists():
        gdir.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", url)
    git("remote", "set-url", "origin", url)
    t = time.time()
    have = subprocess.run(["git", "-C", str(gdir), "cat-file", "-e", f"{REVISION}^{{commit}}"], env=env,
                          capture_output=True).returncode == 0
    if not have:
        print(f"  git fetch {url} @ {REVISION[:12]} (labels only, LFS skipped)")
        try:
            git("fetch", "-q", "--depth", "1", "origin", REVISION)
        except subprocess.CalledProcessError:
            print("  shallow fetch by commit refused; fetching full history")
            git("fetch", "-q", "origin")
    tree = git("ls-tree", "-r", "-l", REVISION, capture_output=True, text=True).stdout
    blob = {}
    for line in tree.splitlines():
        meta, path = line.split("\t", 1)
        blob[path] = meta.split()[2]
    miss = [p for p in todo if p not in blob]
    if miss:
        die(f"{len(miss)} files missing from git tree, e.g. {miss[:3]}")
    cat = subprocess.Popen(["git", "-C", str(gdir), "cat-file", "--batch"], env=env,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for p in todo:
        cat.stdin.write(f"{blob[p]}\n".encode())
        cat.stdin.flush()
        sha, typ, size = cat.stdout.readline().decode().split()
        data = cat.stdout.read(int(size))
        cat.stdout.read(1)
        if typ != "blob" or sha != files[p]["blob_id"]:
            die(f"git object for {p} is {sha} ({typ}), Hub listing says {files[p]['blob_id']}")
        q = out / p
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(data)
    cat.stdin.close()
    cat.wait()
    print(f"  wrote {len(todo)} plain-git files in {time.time() - t:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw/rdd_hf")
    ap.add_argument("--workers", type=int, default=16, help="parallel downloads / hash threads")
    ap.add_argument("--probe", action="store_true", help="check the routes with a few small requests")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--retries", type=int, default=20, help="download passes before giving up")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # live log under nohup

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Keep Xet's scratch space on this (data) disk, not on a small system disk; no chunk cache needed.
    os.environ.setdefault("HF_XET_CACHE", str(out.parent / f".{out.name}_xet"))
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    for k in ("http_proxy", "https_proxy", "no_proxy"):  # some clients only read the upper-case names
        if os.environ.get(k) and not os.environ.get(k.upper()):
            os.environ[k.upper()] = os.environ[k]

    from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download

    try:
        from huggingface_hub.utils._runtime import is_xet_available
    except ImportError:  # other huggingface_hub versions
        import importlib.util

        def is_xet_available():
            return importlib.util.find_spec("hf_xet") is not None and not constants.HF_HUB_DISABLE_XET

    endpoint = constants.ENDPOINT
    xet = is_xet_available() and not constants.HF_HUB_DISABLE_XET
    proxy = os.environ.get("HTTPS_PROXY") or "none"
    print(f"repo {REPO}@{REVISION[:12]}  endpoint {endpoint}  xet {'on' if xet else 'off'}  proxy {proxy}")
    if not xet:
        print("  WARNING: without Xet every image costs a /resolve request and the server will rate-limit (429).\n"
              "  On AutoDL use:  source /etc/network_turbo; unset HF_ENDPOINT HF_HUB_DISABLE_XET")

    t0 = time.time()
    files = remote_files(REPO, REVISION, out / ".remote_files.json")
    n_img = sum(p.lower().endswith(IMG_EXT) for p in files)
    print(f"snapshot: {len(files)} files ({n_img} images), {sum(v['size'] for v in files.values()) / 1e9:.2f} GB "
          f"listed in {time.time() - t0:.0f}s")

    if a.probe:
        t = time.time()
        r = subprocess.run(["git", "ls-remote", f"{endpoint}/datasets/{REPO}"], capture_output=True, text=True,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=120)
        print(f"  git ls-remote: {'ok' if r.returncode == 0 else 'FAILED ' + r.stderr.strip()[:200]} "
              f"({time.time() - t:.1f}s)")
        t = time.time()
        n = sum(1 for _ in HfApi().list_repo_tree(REPO, path_in_repo="data", revision=REVISION, repo_type="dataset"))
        print(f"  Hub API: ok ({n} entries, {time.time() - t:.1f}s)")
        imgs = [p for p in sorted(files) if p.lower().endswith(IMG_EXT) and not (out / p).exists()][:3]
        t = time.time()
        for p in imgs:
            hf_hub_download(REPO, p, repo_type="dataset", revision=REVISION, local_dir=out, headers=HEADERS)
        kb = sum(files[p]["size"] for p in imgs) / 1e3
        print(f"  {len(imgs)} images ({kb:.0f} kB) in {time.time() - t:.1f}s via {'Xet' if xet else '/resolve'}")
        _, bad = verify(out, {p: files[p] for p in imgs}, 2, repair=True)
        ok = r.returncode == 0 and not bad
        print("probe OK - run without --probe for the full download" if ok else "probe FAILED")
        return

    if not a.verify_only:
        git_small_files(out, endpoint, files)
        for k in range(1, a.retries + 1):
            try:
                t = time.time()
                snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=out,
                                  allow_patterns=["data/images/*"], max_workers=a.workers, headers=HEADERS)
                print(f"image pass {k} finished in {(time.time() - t) / 60:.1f} min")
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - network blips: the next pass skips finished files
                print(f"image pass {k} interrupted: {type(e).__name__}: {e}; retrying in 30 s")
                time.sleep(30)
        else:
            die("download did not finish; rerun the same command to continue")

    shas, bad = verify(out, files, a.workers, repair=True)
    if bad:
        die(f"{len(bad)} files missing or corrupt - rerun `python fetch_hf.py --out {a.out}`")
    write_manifest(out, files, shas, endpoint)
    print("fetch OK")


if __name__ == "__main__":
    main()
