"""The DeepStreaks hand-off works on this machine: real subprocess, real models.

Offline, no telescope data. Covers what differs between computers: finding the second
environment's interpreter, the server protocol, and which device does the scoring.
Run: python -m ztf_data.tests.test_streak_scorer
"""

import tempfile

import numpy as np

import config  # noqa: F401
import ztf_classification.pipeline as pipeline
from streak_testing.synthetic_streaks import make_dataset


def test_streak_scorer():
    np.random.seed(0)
    stamps, labels = make_dataset(4)
    ids = [f"{lab}_{i}" for i, lab in enumerate(labels)]
    with tempfile.TemporaryDirectory() as tmp:
        warm = pipeline.run_streak_subprocess(stamps, ids, tmp)
        assert pipeline._STREAK_SERVER, "persistent server did not stay up"
        cold = pipeline._run_streak_oneshot(*pipeline._write_streak_job(stamps, ids, tmp))
    assert warm == cold, "server and one-shot scoring disagree"
    short = [warm[i]["route"] for i in ids if i.startswith("short")]
    noise = [warm[i]["route"] for i in ids if i.startswith("noise")]
    assert set(short) == {"SHORT_NEA_CANDIDATE"}, short
    # The models were never validated on artificial noise, so only require that they are
    # not accepting everything; test_streak_injection checks rejection on real sky.
    assert set(noise) != {"SHORT_NEA_CANDIDATE"}, noise


if __name__ == "__main__":
    test_streak_scorer()
    print("OK: short streaks accepted, not everything accepted, server == one-shot")
