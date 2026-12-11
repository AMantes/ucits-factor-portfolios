import pytest

import factorgrowth as fg
from factorgrowth.model import base_config


@pytest.fixture(scope="session")
def data():
    return fg.load_data()


@pytest.fixture(scope="session")
def cfg():
    return fg.load_config()


@pytest.fixture(scope="session")
def model(data, cfg):
    return fg.build_model(data, cfg)


@pytest.fixture(scope="session")
def base_cfg(cfg):
    return base_config(cfg)
