import pathlib

import pytest
from omegaconf import OmegaConf

CONFIG_PATH = pathlib.Path(__file__).resolve().parents[1] / "conf" / "config.yaml"


@pytest.fixture
def cfg():
    """The project's default config, loaded fresh for each test so tests can change it."""
    return OmegaConf.load(CONFIG_PATH)
