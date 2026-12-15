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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path,
                        help="Directory containing the three checkpoint ZIPs")
    args = parser.parse_args()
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
    entries = {name: sha for archive in archives.values()
               for name, sha in archive["members"].items()}
    if entries != expected or len(entries) != 39:
        raise ValueError("Checkpoint index differs from the experimental records")
    print("Verified the index for 39 additional checkpoints against both manifests")
    if args.weights is None:
        print("To check the downloaded files, add --weights DIRECTORY")
        return
    for filename, entry in archives.items():
        path = args.weights / filename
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
