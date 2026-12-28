"""
DeepStreaks motion/streak branch — core inference library (Phase 1).

Loads the pretrained DeepStreaks CNN families (rb / kd / sl) and runs the
3-gate cascade on 144x144x1 streak cutouts. Pretrained ONLY — no training.

Runs in the isolated .venv_streaks (TF 2.15 / Keras 2.15), NOT the main venv:
    .venv_streaks/bin/python streak_testing/<script>.py

Version wall (same as braai): the models were serialized with Keras 2.2.4, so
model_from_json loads the architecture natively here, but load_weights() fails
on the old HDF5 group layout -> we load weights MANUALLY BY NAME via h5py.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# NOCTIS_DEVICE = auto (default: GPU if there is one and it passes the check below),
# cpu, or gpu (same as auto, but an error instead of a quiet CPU run).
DEVICE = os.environ.get("NOCTIS_DEVICE", "auto").strip().lower() or "auto"
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import json
import sys

import h5py
import numpy as np
import tensorflow as tf
from keras.models import model_from_json

# project root -> the vendored DeepStreaks clone
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "DeepStreaks", "service", "models")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "DeepStreaks", "service", "code", "config.json")

# the 3 families, each an ensemble of 3 architectures. "pass" = >=1 member > 0.5. 
FAMILIES = ("rb", "kd", "sl")
ARCHS = ("vgg6", "resnet50", "densenet121")
THRESHOLD = 0.5

# where score_families runs: "default" (no GPU in play), or "cpu"/"gpu" on a machine
# that has one. Set by _choose_device.
_place = "default"


def _log(msg):
    # stderr, never stdout: the scoring server's stdout is a JSON protocol
    print(f"[deepstreaks] {msg}", file=sys.stderr, flush=True)


def _visible_gpus():
    if DEVICE not in ("auto", "cpu", "gpu"):
        raise ValueError(f"NOCTIS_DEVICE={DEVICE!r}: use auto, cpu or gpu")
    gpus = tf.config.list_physical_devices("GPU")
    if DEVICE == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return []
    for g in gpus:      # several workers can share one card
        with contextlib.suppress(ValueError, RuntimeError):
            tf.config.experimental.set_memory_growth(g, True)
    return gpus


def _choose_device(models, gpus):
    """Use the GPU only if it reproduces the CPU's scores.

    LOAD-BEARING. Apple's tensorflow-metal runs these models 3.6x faster and WRONG: the
    VGG6 scores differ by up to 1.0, with no error raised. Speed is never worth that, so
    every GPU has to agree with the CPU on known stamps before it may score real ones.
    """
    global _place
    _place = "default"
    if not gpus:
        if DEVICE == "gpu":
            raise RuntimeError("NOCTIS_DEVICE=gpu, but TensorFlow sees no GPU")
        _log("scoring on CPU")
        return
    from streak_testing.synthetic_streaks import make_dataset
    state = np.random.get_state()
    np.random.seed(0)
    x = make_dataset(6)[0].astype(np.float32)
    np.random.set_state(state)
    try:
        _place = "cpu"
        cpu = score_families(models, x)
        _place = "gpu"
        gpu = score_families(models, x)
        # np.max, not max(): it propagates a NaN score, which then fails the test below
        worst = float(np.max([np.abs(cpu[f][a] - gpu[f][a]) for f in cpu for a in cpu[f]]))
    except Exception as exc:
        worst, why = float("inf"), f"failed: {type(exc).__name__}"
    else:
        why = f"disagrees with the CPU (scores differ by up to {worst:.2f})"
    _place = "gpu" if worst < 0.02 else "cpu"
    if _place == "gpu":
        _log(f"scoring on GPU (matches the CPU to {worst:.4f})")
    elif DEVICE == "gpu":
        raise RuntimeError(f"NOCTIS_DEVICE=gpu, but this GPU {why}")
    else:
        _log(f"GPU ignored: it {why}. Scoring on CPU")

# load a single model: architecture from JSON, weights MANUALLY via h5py.
#
# Why manual: the .weights.h5 files were written by Keras 2.2.4, and modern
# h5py-3 can't read their attribute strings the way Keras' own load_weights
# expects (fails with KeyError: 'vars' doesn't exist), even under tf-keras.
# Downgrading h5py<3 won't build on arm64/py3.11, so we parse the H5 ourselves.
#
# The load-bearing subtlety (cost hours to find): weight ORDER must come from
# each layer group's `weight_names` attribute — the authoritative order Keras
# saved. A naive sorted() puts BatchNorm 'beta' before 'gamma' (alphabetical)
# and silently corrupts every BN layer in ResNet/DenseNet. We also resolve each
# dataset by walking the group recursively (DenseNet nests deeper than 1 level).
def _load_one(base_name):
    base = os.path.join(MODELS_DIR, base_name)
    with open(base + ".architecture.json") as f:
        model = model_from_json(f.read())

    by_name = {layer.name: layer for layer in model.layers}
    with h5py.File(base + ".weights.h5", "r") as f:
        top_names = [n.decode() if isinstance(n, bytes) else n
                     for n in f.attrs["layer_names"]]
        for ln in top_names:
            grp = f[ln]
            weight_names = grp.attrs.get("weight_names")
            if weight_names is None or len(weight_names) == 0:
                continue                      # weightless layer (pool/dropout/flatten)
            weight_names = [w.decode() if isinstance(w, bytes) else w
                            for w in weight_names]

            # collect every dataset in this layer group, keyed by basename
            found = {}
            def _collect(g):
                for k in g.keys():
                    item = g[k]
                    if isinstance(item, h5py.Dataset):
                        found[k] = item[()]
                    else:
                        _collect(item)
            _collect(grp)

            # set weights in the file's authoritative order (kernel/bias, or
            # gamma/beta/moving_mean/moving_variance for BatchNorm)
            ordered = [found[w.split("/")[-1]] for w in weight_names]
            by_name[ln].set_weights(ordered)
    return model

#Load all 9 models -> nested dict {family: {arch: model}}. Uses the 'models'
# block of config.json to map family+arch -> the on-disk base name.
def load_deepstreaks():
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)["models"]

    gpus = _visible_gpus()          # before any model exists: TF fixes devices on first use
    models = {fam: {} for fam in FAMILIES}
    for fam in FAMILIES:
        for arch in ARCHS:
            base_name = cfg[f"{fam}_{arch}"]
            models[fam][arch] = _load_one(base_name)
    _choose_device(models, gpus)
    return models

# Score a batch of (N,144,144,1) images through every model. 
# Returns {family: {arch: (N,) scores}}. 
def score_families(models, batch):
    out = {}
    for fam in FAMILIES:
        out[fam] = {}
        for arch in ARCHS:
            model = models[fam][arch]
            if _place == "default":
                preds = model.predict(batch, verbose=0)
            else:
                # direct calls, not predict(): predict caches a graph whose device is
                # fixed on first use, so a CPU/GPU comparison would compare nothing
                with tf.device("/CPU:0" if _place == "cpu" else "/GPU:0"):
                    preds = np.concatenate([model(batch[i:i + 32], training=False).numpy()
                                            for i in range(0, len(batch), 32)])
            out[fam][arch] = preds.reshape(-1) # (N, 1) -> (N,)
    return out

# apply the DeepStreaks cascade to image i using the ensemble "OR" rule. 
# returns a dict: per-family pass/fail + a final routing label. 
def cascade_decision(scores, i):
    def family_pass(fam):
        return any(scores[fam][arch][i] > THRESHOLD for arch in ARCHS)

    rb_pass = family_pass("rb")
    kd_pass = family_pass("kd")
    # sl POLARITY (resolved empirically on the synthetic smoke test): the ensemble
    # scores known-SHORT streaks ~1.0 and known-LONG streaks ~0.55, so sl_pass
    # (>0.5) means SHORT (= a fast asteroid), NOT long. Do not flip this without
    # re-running the sl polarity probe in test_cascade_synthetic.py.
    sl_short = family_pass("sl")

    if not rb_pass:
        route = "BOGUS"
    elif not kd_pass:
        route = "COSMIC_RAY"
    elif sl_short:
        route = "SHORT_NEA_CANDIDATE"
    else:
        route = "LONG_SATELLITE"

    return {
        "rb_pass": rb_pass,
        "kd_pass": kd_pass,
        "sl_short": sl_short,
        "route": route,
    }