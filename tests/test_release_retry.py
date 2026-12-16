"""Pure tests for the immutable-artifact retry guard (no network calls)."""
import pytest

from scripts.check_pypi_release import check_existing


def test_no_existing_artifacts() -> None:
    assert check_existing({"wheel": "abc"}, []) == (False, False)


def test_partial_and_complete_retry() -> None:
    entry = {"filename": "wheel", "digests": {"sha256": "abc"}}
    assert check_existing({"wheel": "abc", "sdist": "def"}, [entry]) == (True, False)
    assert check_existing({"wheel": "abc"}, [entry]) == (True, True)


@pytest.mark.parametrize("entry", [
    {"filename": "wheel", "digests": {"sha256": "other"}},
    {"filename": "other", "digests": {"sha256": "abc"}},
    {"filename": "wheel", "digests": {"sha256": "abc"}, "yanked": True},
])
def test_refuse_different_or_yanked_artifact(entry: dict) -> None:
    with pytest.raises(ValueError):
        check_existing({"wheel": "abc"}, [entry])
