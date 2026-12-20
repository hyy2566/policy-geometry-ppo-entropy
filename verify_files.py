"""Verify frozen records and optional release archives without loading models."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def digest(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def check_file(path, expected):
    with path.open("rb") as stream:
        if digest(stream) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def check_release(folder, release):
    """Check the full download set and compare each paper and data file with Git."""
    if (folder / "SHA256SUMS.txt").read_bytes() != (ROOT / "SHA256SUMS.txt").read_bytes():
        raise ValueError("Download checksums do not match the repository")
    for name, expected in release.items():
        check_file(folder / name, expected)
    expected_paper = {"main.tex", "references.bib", "README.txt", "fancyhdr.sty", "tmlr.sty", "tmlr.bst"}
    expected_paper.update(f"figures/{p.name}" for p in (ROOT / "paper/figures").glob("figure*")
                          if p.suffix in {".pdf", ".png"})
    expected_cpu = {"SHA256SUMS.txt"}
    for line in (ROOT / "motor_cpu/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected_cpu.add(line.split("  ", 1)[1])
    expected_october = {"manifest.json"} | {entry["path"] for entry in read("october/manifest.json")["files"]}
    packages = [
        ("11675_TMLR_CameraReady_LaTeX.zip", "paper", expected_paper),
        ("11675_Motor_CPU_Records.zip", "motor_cpu", expected_cpu),
        ("11675_October_supplement.zip", "october", expected_october),
    ]
    for name, subdir, expected in packages:
        with ZipFile(folder / name) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError(f"Unexpected file list in {name}")
            for member in expected:
                if archive.read(member) != (ROOT / subdir / member).read_bytes():
                    raise ValueError(f"File differs from Git: {name} / {member}")
            print(f"{name}: verified {len(expected)} members against the repository")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--weights", type=Path,
                        help="Directory containing the three checkpoint ZIPs")
    options.add_argument("--release", type=Path,
                         help="Directory containing all eight release files, including SHA256SUMS.txt")
    args = parser.parse_args()
    cpu_dir = ROOT / "motor_cpu"
    entries = (cpu_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected_hash, name = line.split("  ", 1)
        check_file(cpu_dir / name, expected_hash)
    print(f"motor_cpu: verified {len(entries)} files including three CPU records")
    release = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected_hash, name = line.split("  ", 1)
        release[name] = expected_hash
    pdf = "11675_TMLR_CameraReady.pdf"
    check_file(ROOT / "paper" / pdf, release[pdf])
    print("Verified paper PDF against the release checksums")
    if args.release is not None:
        check_release(args.release, release)
    original = read("original/release_manifest.json")
    october = read("october/manifest.json")
    for folder, records, key in [
        ("original", original["artifacts"], "sha256"),
        ("october", october["files"], "packaged_sha256"),
    ]:
        for record in records:
            check_file(ROOT / folder / record["path"], record[key])
        print(f"{folder}: verified {len(records)} archived files")

    expected = {
        item["path"].replace("\\", "/"): item["sha256"]
        for item in original["sb3_checkpoints"] + original["table1_checkpoints"]
    }
    for item in october["coefficient_evaluations"]:
        name = item["checkpoint"].replace("\\", "/").removeprefix("<PROJECT_ROOT>/")
        if name.startswith("dog_runs_final3m/"):
            check_file(ROOT / "original" / name, item["checkpoint_sha256"])
        else:
            expected[name] = item["checkpoint_sha256"]
    archives = read("checkpoints.json")
    for filename, entry in archives.items():
        if release[filename] != entry["sha256"]:
            raise ValueError(f"Release checksum differs from checkpoint index for {filename}")
    entries = {name: sha for archive in archives.values()
               for name, sha in archive["members"].items()}
    if entries != expected or len(entries) != 39:
        raise ValueError("Checkpoint index differs from the experimental records")
    print("Verified the index for 39 additional checkpoints against both manifests")
    weights = args.release or args.weights
    if weights is None:
        print("To check all release files, add --release DIRECTORY")
        return
    for filename, entry in archives.items():
        path = weights / filename
        check_file(path, entry["sha256"])
        with ZipFile(path) as archive:
            if sorted(archive.namelist()) != sorted(entry["members"]):
                raise ValueError(f"Unexpected archive contents in {filename}")
            for name, sha in entry["members"].items():
                with archive.open(name) as stream:
                    if digest(stream) != sha:
                        raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"{filename}: verified archive and {len(entry['members'])} checkpoints")


if __name__ == "__main__":
    main()
