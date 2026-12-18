"""Fetch the pinned BSDS dependency and build its native matcher locally."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

REVISION = "79da036c6facf8f121f482b59f782551fe7a9123"
URL = f"https://codeload.github.com/Britefury/py-bsds500/tar.gz/{REVISION}"
ARCHIVE_SHA256 = "87b038d7f7f035c50b6e1cdd0b9fe6c02a2300c609bcf0d08906856b464aae36"
EVAL_SHA256 = "fe4c1c9abf7cd8c1c44fa6c1c0b09950888d8ddade670c6fea56935c8456c5cc"
PYX_SHA256 = "f95a796fe998661a8ee1390c3a90f904684fbe36d4c7b5fa5ad423fda8f31982"


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path.name}")


def patch_evaluator(source):
    path = source / "bsds/evaluate_boundaries.py"
    text = path.read_text()
    text = text.replace("apply_thinning=True):", "apply_thinning=False):", 1)
    text = text.replace("apply_thinning=True,", "apply_thinning=False,", 1)
    start, end = text.index("        for gt in gt_boundaries:\n"), text.index("        # Precision\n        sum_p[i_t]")
    text = text[:start] + """#         for gt in gt_boundaries:
        gt = gt_boundaries
#         print(predicted_boundaries_bin.shape,gt.shape)

        match1, match2, cost, oc = correspond_pixels.correspond_pixels(
            predicted_boundaries_bin, gt, max_dist=max_dist
        )
        match1 = match1 > 0
        match2 = match2 > 0
        # Precision accumulator
        acc_prec = acc_prec | match1
        # Recall
        sum_r[i_t] = gt.sum()
        count_r[i_t] = match2.sum()

""" + text[end:]
    text = text.replace("\n                  progress=None):\n", "\n                  progress=None, apply_thinning = False):\n", 1)
    text = text.replace("                                apply_thinning=True)", "                                apply_thinning = False)")
    path.write_text(text)
    check(path, EVAL_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-archive", type=Path, help="Use a local copy of the exact pinned archive")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / ".bsds"
    if destination.exists():
        raise FileExistsError(f"Existing dependency directory {destination}")
    with tempfile.TemporaryDirectory(prefix="nbm-bsds-", dir=destination.parent) as temporary:
        root = Path(temporary)
        archive = args.upstream_archive
        if archive is None:
            archive = root / "upstream.tar.gz"
            with urlopen(URL, timeout=30) as response:
                data = response.read(1_000_001)
            if len(data) > 1_000_000:
                raise ValueError("Unexpected archive size")
            archive.write_bytes(data)
        check(archive, ARCHIVE_SHA256)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        source = root / f"py-bsds500-{REVISION}"
        check(source / "bsds/correspond_pixels.pyx", PYX_SHA256)
        patch_evaluator(source)
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=source, check=True)
        destination.mkdir()
        shutil.move(str(source / "bsds"), destination)
        shutil.move(str(source / "src"), destination)
        shutil.copy2(source / "README.md", destination / "UPSTREAM_README.md")
        print(f"Built the frozen-protocol BSDS dependency in {destination}")


if __name__ == "__main__":
    main()

