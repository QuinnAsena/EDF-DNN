"""The historical table's source, and the copy that runs read.

The definitive file is the colleague's, on the team's network drive
(Windows Z:, mounted at /mnt/z in WSL). Reading it there from WSL takes over
an hour (1 GB in 31 minutes, NOTES 2026-12-11), so runs read a copy in
data/, made from Windows (Explorer) and never edited. Before every read the
copy is compared with the source, and a copy that differs, or a source that
can't be reached, stops the run: better a run that breaks than one that
quietly uses an outdated copy (the user, 2026-12-11).

The comparison uses the file's size and last-modified time, which the drive
gives without reading the file, like file.info() in R. A copy made with
Explorer keeps the source's modified time.

Run on its own, it checks the copy named in configs/data.yaml:
    pixi run check-data
"""

from datetime import datetime
from pathlib import Path

import yaml

# The repo's top folder, found from this file's location
# (src/edf_dnn/data/source.py -> up 3 folders), so relative paths in the
# configs work whatever folder the command is started from
REPO_ROOT = Path(__file__).resolve().parents[3]

# Modified times closer than this count as the same: some file systems
# store them only to the nearest 2 seconds
SAME_TIME_SECONDS = 2


def load_data_config():
    """configs/data.yaml, as a plain dictionary (like yaml::read_yaml())."""
    with open(REPO_ROOT / "configs" / "data.yaml") as file:
        return yaml.safe_load(file)


def describe_file(path):
    """Which version of a file this is, in one line: its size and modified time."""
    info = Path(path).stat()
    modified = datetime.fromtimestamp(info.st_mtime).isoformat(sep=" ", timespec="seconds")
    return f"{info.st_size:,} bytes, modified {modified}"


def check_copy_matches_source(copy_path, source_path):
    """Stop unless the copy has the source's size and modified time.

    Raises FileNotFoundError if either file can't be found (for the source,
    usually: the network drive isn't mounted), and RuntimeError if they differ.
    """
    copy_path, source_path = Path(copy_path), Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Can't find the source {source_path}. Is the network drive "
                                f"mounted? It is gone after WSL restarts (runbook, 'The data')")
    if not copy_path.exists():
        raise FileNotFoundError(f"No copy of the source at {copy_path}: copy {source_path.name} "
                                f"there from Windows (runbook, 'The data')")

    source, copy = source_path.stat(), copy_path.stat()
    same_size = copy.st_size == source.st_size
    same_time = abs(copy.st_mtime - source.st_mtime) <= SAME_TIME_SECONDS
    if not (same_size and same_time):
        raise RuntimeError(f"The copy differs from the source, so it may be out of date.\n"
                           f"  source: {source_path} ({describe_file(source_path)})\n"
                           f"  copy:   {copy_path} ({describe_file(copy_path)})\n"
                           f"Copy the source again from Windows (runbook, 'The data')")


def historical_table_path(data):
    """The historical table to read, as data.yaml names it: the copy, once checked against the source."""
    # An absolute path (the mounted network drive) is used as it is; a
    # relative one is taken from the repo root
    copy_path = REPO_ROOT / data["data_dir"] / data["historical_table"]
    source_path = REPO_ROOT / data["source_dir"] / data["historical_table"]
    # data_dir = source_dir: reading the source itself (e.g. on a computer
    # with a fast link to the drive), so there is no copy to compare
    if copy_path.resolve() != source_path.resolve():
        check_copy_matches_source(copy_path, source_path)
    return copy_path


if __name__ == "__main__":
    # Runs only as a command (pixi run check-data), not when imported
    path = historical_table_path(load_data_config())
    print(f"The copy matches the source: {path} ({describe_file(path)})")
