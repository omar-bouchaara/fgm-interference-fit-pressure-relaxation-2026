"""Restore the 57 optional R5 files from the published SQLite database."""
import argparse
import csv
import hashlib
import io
import sqlite3
import zipfile
import zlib
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE = "fgm-interference-fit-creep-results-v1.0.0.sqlite"
DB_SHA256 = "5df83c31e3836c60aa19f62512d33c838ce6329fa07629e650aed1d95815b585"
ZIP_SHA256 = "f424b7421859a2ab649c03f619076b8082d65a3992440abe58614717ce835600"


def read_archive(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DB_SHA256:
            raise ValueError("Database checksum mismatch. Use the v1.0.0 SQLite download.")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            "SELECT values_zlib FROM reference_arrays WHERE name=? AND field=?",
            ("r5/numerical-data.npz", "zip_bytes"),
        ).fetchone()
    if row is None:
        raise ValueError("The database does not contain the R5 fields.")
    raw = zlib.decompress(row[0])
    if hashlib.sha256(raw).hexdigest() != ZIP_SHA256:
        raise ValueError("Embedded archive checksum mismatch.")
    return raw


def restore(path):
    with (ROOT / "manifests/OPTIONAL.tsv").open(encoding="utf-8", newline="") as stream:
        files = {r["path"]: r for r in csv.DictReader(stream, delimiter="\t")}
    with zipfile.ZipFile(io.BytesIO(read_archive(path))) as archive:
        names = archive.namelist()
        if len(names) != 57 or sorted("data/" + n for n in names) != sorted(files):
            raise ValueError("Archive contents do not match manifests/OPTIONAL.tsv.")
        pending = []
        for name in names:
            entry = files["data/" + name]
            target = ROOT / "data" / name
            if not target.resolve().is_relative_to(ROOT / "data"):
                raise ValueError(f"Unexpected destination for {name}")
            content = archive.read(name)
            if (len(content) != int(entry["bytes"])
                    or hashlib.sha256(content).hexdigest() != entry["sha256"]):
                raise ValueError(f"Invalid R5 data for {name}")
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f"Existing file differs. Move it before retrying: {target}")
            else:
                pending.append((target, content))

    for target, content in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
    print(f"Verified 57 optional R5 files. Restored {len(pending)} under data/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, nargs="?", default=ROOT / DATABASE,
                        help=f"SQLite download (defaults to {DATABASE} at the repository root)")
    try:
        restore(parser.parse_args().database)
    except (OSError, ValueError, sqlite3.Error, zipfile.BadZipFile, zlib.error) as error:
        raise SystemExit(f"Cannot restore R5 data: {error}") from None
