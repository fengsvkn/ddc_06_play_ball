from pathlib import Path
import pytest
from kendama.config import Project
@pytest.fixture(scope='session')
def project():return Project(Path(__file__).resolve().parents[1])
