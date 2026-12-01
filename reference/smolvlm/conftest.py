"""Reference-only relocation harness; historical source/tests stay unchanged."""
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def canonical_frozen_dataset(monkeypatch):
    from smolvlm_probing import data

    original = data.load_dataset
    canonical = Path(__file__).resolve().parents[2] / 'data' / 'drivelm_attention_v1'

    def load_dataset(directory=None):
        return original(canonical if directory is None else directory)

    monkeypatch.setattr(data, 'load_dataset', load_dataset)
