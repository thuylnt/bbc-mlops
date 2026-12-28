import pytest
from hydra import compose, initialize_config_dir

from common import ROOT


@pytest.fixture
def make_cfg():
    """Compose the real configuration of the project, with optional overrides."""

    def make(*overrides):
        with initialize_config_dir(str(ROOT / "conf"), version_base="1.3"):
            return compose("config", overrides=list(overrides))

    return make
