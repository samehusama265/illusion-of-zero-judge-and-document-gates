"""Tests for app.seeding."""

from __future__ import annotations

import random

import numpy as np

from app.seeding import set_global_seed


def test_seed_makes_random_streams_repeatable() -> None:
    set_global_seed(99)
    a = (random.random(), float(np.random.rand()))
    set_global_seed(99)
    b = (random.random(), float(np.random.rand()))
    assert a == b
