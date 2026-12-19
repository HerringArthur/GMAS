"""Download and unpack one GMAS retriever in the retriever environment.

python examples/search/gmas_download.py --repo_id OWNER/GMAS-Wiki25-Retriever --local_dir ~/data/gmas_search/wiki25
"""
import argparse
import gzip
import os
import shutil
import sys
from pathlib import Path

if __package__:
    from examples.gmas_artifacts import Release, default_repo, require, sha256, staging
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gmas_artifacts import Release, default_repo, require, sha256, staging


def prepare(release, dest, corpus):
    m = release.manifest
    require(m["corpus_name"] == corpus and m["index_type"] == "IndexFlatIP" and
            m["precision"] == "float32" and m["pooling"] == "last_token" and m["normalize"] and
            m["encoder"]["mrl_dim"] > 0 and m["corpus_num_rows"] > 0, "Unsupported retriever settings")
    parts = m["index_parts"]
    require(parts and parts == [f"index/part_{i:03d}" for i in range(len(parts))], "Invalid index order")
    index, text = dest / f"{corpus}.index", dest / f"{corpus}.jsonl"
    if not text.is_file() or sha256(text) != m["corpus_sha256"]:
        with staging(text) as tmp:
            with gzip.open(release.checked(f"corpus/{corpus}.jsonl.gz"), "rb") as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 4 << 20)
            require(sha256(tmp) == m["corpus_sha256"], "Corpus checksum mismatch")
    if not index.is_file() or sha256(index) != m["index_sha256"]:
        with staging(index) as tmp:
            with tmp.open("wb") as out:
                for name in parts:
                    with release.checked(name).open("rb") as src:
                        shutil.copyfileobj(src, out, 4 << 20)
            require(sha256(tmp) == m["index_sha256"], "Merged index checksum mismatch")
    release.save(dest / "manifest.json")
    print("Ready:", index, text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", choices=("wiki25", "browsecomp_plus"), default="wiki25")
    p.add_argument("--repo_id")
    p.add_argument("--revision", default="main")
    p.add_argument("--release_id")
    p.add_argument("--local_dir", help="Directory for the final .index, .jsonl and manifest")
    args = p.parse_args()
    name = "GMAS-Wiki25-Retriever" if args.corpus == "wiki25" else "GMAS-BrowseComp-Plus-Retriever"
    dest = args.local_dir or os.path.join(os.getenv("DATA_DIR", "~/data/gmas_search"), args.corpus)
    release = Release(args.repo_id or default_repo(name), args.revision, args.corpus, args.release_id)
    prepare(release, Path(dest).expanduser(), args.corpus)


if __name__ == "__main__":
    main()
