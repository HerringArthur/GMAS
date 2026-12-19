"""Download helpers for the two GMAS prepare commands. Requires only huggingface_hub."""
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def staging(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def default_repo(name):
    owner = os.getenv("GMAS_HF_NAMESPACE")
    return f"{owner}/{name}" if owner else None


class Release:
    """Read an immutable Hub snapshot or a local directory containing a packaged manifest."""

    def __init__(self, repo, revision, component, release_id=None):
        require(repo, "Set GMAS_HF_NAMESPACE or provide a repository ID or local release directory.")
        self.repo = repo
        self.local = Path(repo).expanduser()
        self.revision = revision
        if not self.local.is_dir():
            from huggingface_hub import HfApi
            self.revision = HfApi().dataset_info(repo, revision=revision).sha
        self.manifest = json.loads(self.fetch("manifest.json").read_text())
        m = self.manifest
        require(m["schema_version"] == 1 and m["component"] == component, "Unsupported or wrong GMAS release")
        require(not release_id or release_id == m["release_id"], "Wrong release ID")
        print(repo, self.revision, m["release_id"])

    def fetch(self, name):
        if self.local.is_dir():
            return self.local / name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=self.repo, repo_type="dataset", revision=self.revision, filename=name))

    def checked(self, name):
        entry = self.manifest["files"][name]
        path = self.fetch(name)
        require(path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"],
                f"Corrupt or mismatched artifact: {name}")
        return path

    def copy(self, name, dest):
        expected = self.manifest["files"][name]["sha256"]
        if dest.is_file() and sha256(dest) == expected:
            return
        with staging(dest) as tmp:
            shutil.copyfile(self.checked(name), tmp)

    def save(self, dest):
        with staging(dest) as tmp:
            tmp.write_text(json.dumps(self.manifest, indent=2) + "\n")
