import pytest

from fixtures_data import make_data_root


@pytest.fixture(scope="session")
def quick_root(tmp_path_factory):
    """One --quick run over every data type, source and split (2 seeds), on fixture copies of the real datasets.
    Shared by every test module; tests that modify it must copy it first."""
    from radar.core import run
    root = tmp_path_factory.mktemp("root")
    make_data_root(root / "data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RADAR_ROOT", str(root))
        mp.setenv("RADAR_DATA", str(root / "data"))
        run.main(["--data", "all", "--source", "all", "--split", "all", "--seeds", "0", "1", "--quick"])
    return root
