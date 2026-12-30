"""Build private local candidate archives, verify by extraction, never publish."""

from pathlib import Path
import subprocess, sys, os, hashlib, zipfile, tempfile, shutil


def sha(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def persist(p):
    with p.open("rb") as h:
        os.fsync(h.fileno())


def verify(cmd, cwd):
    return subprocess.run(
        cmd,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout


def archive(root, paths, dest, name):
    manifest = root / "SHA256_v13.txt"
    manifest.write_text(
        "".join(sha(root / p) + "  " + str(p) + "\n" for p in sorted(paths))
    )
    tmp = dest / (name + ".partial")
    final = dest / (name + ".zip")
    if final.exists():
        raise FileExistsError(final)
    with zipfile.ZipFile(
        tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for p in sorted(paths + [Path(manifest.name)]):
            assert (
                not p.is_absolute()
                and ".." not in p.parts
                and not (root / p).is_symlink()
            )
            z.write(root / p, p)
    persist(tmp)
    clean = Path(tempfile.mkdtemp(prefix="bbw13-"))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        z.extractall(clean)
    subprocess.run(["sha256sum", "--quiet", "-c", manifest.name], cwd=clean, check=True)
    if name.startswith("BeyondBitWidth_Reproducibility"):
        log = subprocess.run(
            ["bash", "verify_v13.sh"],
            cwd=clean,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(log.stdout, flush=True)
        log.check_returncode()
        assert log.stdout.rstrip().endswith(
            "ALL CHECKS PASSED\nFULL CPU RELEASE VERIFICATION PASS"
        )
    else:
        subprocess.run(
            [sys.executable, "analysis/v13/prose.py", str(clean)], check=True
        )
        assert (clean / "CLAIM_REGISTRY.json").read_bytes() == Path(
            "analysis/claim_registry.json"
        ).read_bytes()
        assert (clean / "TABLE_UPDATES.csv").read_bytes() == Path(
            "analysis/v13/TABLE_UPDATES.csv"
        ).read_bytes()
    tmp.rename(final)
    digest = sha(final)
    side = Path(str(final) + ".sha256")
    side.write_text(digest + "  " + final.name + "\n")
    persist(side)
    os.sync()
    print(final, digest, clean)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    root = Path.cwd()
    if sys.argv[2] == "public":
        files = [
            Path(p)
            for p in subprocess.check_output(["git", "ls-files", "-z"])
            .decode()
            .split("\0")
            if p and p != "SHA256_v13.txt"
        ]
        for p in files:
            assert not (
                {
                    "policy_audit",
                    "REVISION_MAP.md",
                    "reviewer_inputs",
                    "FINAL_REPORT.md",
                    "BASELINE_SHA256.txt",
                }
                & set(p.parts)
            ), p
            if p.suffix.lower() == ".pdf":
                assert str(p).startswith("analysis/output/fig_")
            assert p.suffix.lower() not in [
                ".zip",
                ".docx",
                ".bin",
                ".safetensors",
                ".gguf",
                ".enc",
                ".tmp",
                ".pyc",
                ".pem",
            ], p
        archive(root, files, dest, "BeyondBitWidth_Reproducibility_v1.3.0")
    else:
        h = root.parent / "HANDOFF"
        files = [
            p.relative_to(h)
            for p in h.rglob("*")
            if p.is_file() and p.name != "SHA256_v13.txt"
        ]
        assert all(
            p.suffix.lower() in (".md", ".json", ".csv", ".py", ".png", ".pdf", ".txt")
            for p in files
        )
        archive(h, files, dest, "BeyondBitWidth_Manuscript")
