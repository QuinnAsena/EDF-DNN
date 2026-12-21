"""Tests for edf_dnn.data.source: the copy of the historical table is checked against its source.

Files are made in pytest's temporary folders. Run with:  pixi run test
"""

import os
import shutil

import pytest

import edf_dnn.data.source as source
from edf_dnn.data.source import check_copy_matches_source, describe_file, historical_table_path


@pytest.fixture
def source_and_copy(tmp_path):
    """A source file on a 'network drive' and a faithful copy of it in 'data'."""
    (tmp_path / "network").mkdir()
    (tmp_path / "data").mkdir()
    source_path = tmp_path / "network" / "points.csv"
    source_path.write_text("x,y,burned01\n600,1800,1\n")
    copy_path = tmp_path / "data" / "points.csv"
    shutil.copy2(source_path, copy_path)   # copy2 keeps the modified time, as Explorer does
    return source_path, copy_path


def test_a_faithful_copy_passes(source_and_copy):
    source_path, copy_path = source_and_copy
    check_copy_matches_source(copy_path, source_path)   # no error


def test_a_copy_of_another_size_is_refused(source_and_copy):
    source_path, copy_path = source_and_copy
    # The colleague updates the source: a new row, a new size. The modified
    # time is then set back to the copy's, so only the size tells them apart
    with open(source_path, "a") as file:
        file.write("3000,600,0\n")
    copy_time = os.stat(copy_path).st_mtime
    os.utime(source_path, (copy_time, copy_time))

    with pytest.raises(RuntimeError, match="differs from the source"):
        check_copy_matches_source(copy_path, source_path)


def test_a_copy_of_the_same_size_but_another_time_is_refused(source_and_copy):
    # A value corrected to one of the same length (0.5 -> 0.7) keeps the size:
    # only the modified time tells the versions apart
    source_path, copy_path = source_and_copy
    one_hour_later = os.stat(source_path).st_mtime + 3600
    os.utime(source_path, (one_hour_later, one_hour_later))

    with pytest.raises(RuntimeError, match="differs from the source"):
        check_copy_matches_source(copy_path, source_path)


def test_a_source_that_cant_be_reached_is_refused(source_and_copy):
    # As when the network drive isn't mounted: the source's folder is empty
    source_path, copy_path = source_and_copy
    source_path.unlink()

    with pytest.raises(FileNotFoundError, match="mounted"):
        check_copy_matches_source(copy_path, source_path)


def test_a_missing_copy_is_refused(source_and_copy):
    source_path, copy_path = source_and_copy
    copy_path.unlink()

    with pytest.raises(FileNotFoundError, match="No copy"):
        check_copy_matches_source(copy_path, source_path)


def test_the_path_to_read_is_the_copy_once_checked(source_and_copy, monkeypatch):
    # data_dir relative (taken from the repo root, here the temporary folder),
    # source_dir absolute, as in data.yaml
    source_path, copy_path = source_and_copy
    monkeypatch.setattr(source, "REPO_ROOT", copy_path.parent.parent)
    data = {"data_dir": "data", "source_dir": str(source_path.parent), "historical_table": "points.csv"}

    assert historical_table_path(data) == copy_path

    source_path.write_text("x,y,burned01\n")   # the source changes
    with pytest.raises(RuntimeError, match="differs from the source"):
        historical_table_path(data)


def test_reading_the_source_itself_needs_no_copy(source_and_copy):
    source_path, copy_path = source_and_copy
    copy_path.unlink()
    data = {"data_dir": str(source_path.parent), "source_dir": str(source_path.parent),
            "historical_table": "points.csv"}

    assert historical_table_path(data) == source_path


def test_reading_the_source_itself_says_when_the_drive_is_missing(tmp_path):
    # data_dir = source_dir, as in data.yaml since 2026-12-21, but nothing
    # there (as when Z: isn't mounted after a WSL restart): the plain
    # "mounted?" message, not a file error from deep inside pandas
    unmounted = str(tmp_path / "mnt" / "z")
    data = {"data_dir": unmounted, "source_dir": unmounted, "historical_table": "points.csv"}

    with pytest.raises(FileNotFoundError, match="mounted"):
        historical_table_path(data)


def test_file_is_described_by_size_and_time(source_and_copy):
    source_path, _ = source_and_copy
    assert describe_file(source_path).startswith(f"{source_path.stat().st_size:,} bytes, modified ")
