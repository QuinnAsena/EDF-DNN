"""The historical table's source, and the file that runs read.

The definitive file is the colleague's, on the team's network drive
(Windows Z:, mounted at /mnt/z in WSL). On hansenws2 runs read it there
directly (data_dir = source_dir in data.yaml; the user, 2026-12-21). Where
reading the drive from WSL is slow (the laptop: 1 GB in 31 minutes, NOTES
2026-12-11), data_dir can name a copy, made from Windows (Explorer) and
never edited. Before every read the copy is then compared with the source,
and a copy that differs, or a source that can't be reached, stops the run:
better a run that breaks than one that quietly uses an outdated copy (the
user, 2026-12-11).

The comparison uses the file's size and last-modified time, which the drive
gives without reading the file, like file.info() in R. A copy made with
Explorer keeps the source's modified time.

Run on its own, it checks the file named in configs/data.yaml:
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


def check_source_reachable(source_path):
    """Stop with a plain message if the source can't be found (usually: the network drive isn't mounted)."""
    if not Path(source_path).exists():
        raise FileNotFoundError(f"Can't find the source {source_path}. Is the network drive "
                                f"mounted? It is gone after WSL restarts (runbook, 'The data')")


def check_copy_matches_source(copy_path, source_path):
    """Stop unless the copy has the source's size and modified time.

    Raises FileNotFoundError if either file can't be found (for the source,
    usually: the network drive isn't mounted), and RuntimeError if they differ.
    """
    copy_path, source_path = Path(copy_path), Path(source_path)
    check_source_reachable(source_path)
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


def reads_source_itself(data):
    """True when data.yaml's data_dir is the source folder itself (no copy)."""
    # An absolute path (the mounted network drive) is used as it is; a
    # relative one is taken from the repo root
    return (REPO_ROOT / data["data_dir"]).resolve() == (REPO_ROOT / data["source_dir"]).resolve()


def historical_table_path(data):
    """The historical table to read, as data.yaml names it: the source itself, or a copy checked against it."""
    copy_path = REPO_ROOT / data["data_dir"] / data["historical_table"]
    source_path = REPO_ROOT / data["source_dir"] / data["historical_table"]
    # data_dir = source_dir: reading the source itself (hansenws2, with a
    # fast link to the drive), so there is no copy to compare; but say so
    # plainly if the drive isn't mounted, rather than leave it to pandas
    if reads_source_itself(data):
        check_source_reachable(source_path)
    else:
        check_copy_matches_source(copy_path, source_path)
    return copy_path


if __name__ == "__main__":
    # Runs only as a command (pixi run check-data), not when imported
    data = load_data_config()
    path = historical_table_path(data)
    # With no copy there was nothing to compare: say what was checked
    if reads_source_itself(data):
        print(f"Runs read the source itself, and it is there: {path} ({describe_file(path)})")
    else:
        print(f"The copy matches the source: {path} ({describe_file(path)})")
