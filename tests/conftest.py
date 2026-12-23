import pytest

from tests.synthetic import make_data


@pytest.fixture(scope="session")
def raw():
    """Synthetic data (see tests/synthetic.py): checks behaviour, says nothing about performance."""
    return make_data()
