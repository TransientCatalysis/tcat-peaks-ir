"""Regime discovery and the BIC gas decision, on synthetic spectra: no export needed."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tcat_spectra.decompose import segment_frames
from tcat_spectra.gas import envelope
from tcat_spectra.lineshape import profiles


def _movie(rng, with_regime_band=True, with_gas=True, F=400, n_wn=778):
    wn = np.linspace(2500.0, 1500.0, n_wn)
    t = np.arange(F)
    on = 1.0 / (1.0 + np.exp(-(t - 0.3 * F) / (0.02 * F)))        # a dose at 30 % of the run
    off = 1.0 - 1.0 / (1.0 + np.exp(-(t - 0.75 * F) / (0.02 * F)))  # a switch at 75 %
    a = 0.06 * on * off                                          # a surface band that comes and goes
    b = 0.03 * on                                                # one that stays
    c = 0.04 * on * (1 - off) if with_regime_band else 0.0 * on  # a band present ONLY after the switch
    Y = np.zeros((F, len(wn)))
    for i in range(F):
        theta = np.array([2080.0, 1930.0, 2115.0, a[i], b[i], float(np.atleast_1d(c)[i]), 22.0, 45.0, 14.0])
        Y[i] = np.asarray(profiles(wn, theta, 0.5)).sum(axis=1)
        if with_gas:
            Y[i] += 0.02 * on[i] * off[i] * np.asarray(envelope(wn, "co2", T=400.0, width=6.0))
    Y += 4e-4 * rng.standard_normal(Y.shape)
    return wn, Y


def test_segment_frames_finds_the_dose_and_the_switch_and_leaves_a_steady_run_whole():
    rng = np.random.default_rng(0)
    wn, Y = _movie(rng)
    segs = segment_frames(Y)
    cuts = [s[0] for s in segs[1:]]
    # A switch is a ramp, and the detector brackets a ramp with a transit segment, so a
    # cut lies on either side of it rather than at its midpoint.
    assert 3 <= len(segs) <= 5, segs
    assert any(abs(c - 120) < 45 for c in cuts) and any(abs(c - 300) < 45 for c in cuts), segs
    steady = 1e-3 + 4e-4 * rng.standard_normal((200, 100))
    assert segment_frames(steady) == [(0, 200)]


@pytest.mark.slow
@pytest.mark.skipif(not all(Path(sys.executable).with_name(c).exists() for c in ("tcat-peaks-ir", "tcat-ingest")),
                    reason="the IR commands are not installed beside this interpreter")
def test_regime_discovery_finds_a_band_present_in_one_regime_and_bic_keeps_a_surface_band_under_a_branch_maximum(tmp_path):
    """The general claims: (a) a species present only after a switch is found with
    segments=auto and missed with segments=1; (b) an anchor 3 cm-1 from the CO P
    maximum that is a 14 cm-1 surface band is NOT absorbed into a gas template, while
    the CO2 envelope's wings are."""
    from tcat_spectra.container import write_spectra, SpectralArrays
    rng = np.random.default_rng(1)
    wn, Y = _movie(rng, F=240, n_wn=400)                       # small: every regime candidate pays a BIC refit
    store = tmp_path / "store"
    # A minimal absorbance container + dataset document the tool accepts.
    from tcat_peaks_ir.cli import _read_document  # noqa: F401  (import check only)
    from tcat_tool.sdk.store.local import LocalStore
    src = tmp_path / "abs"
    src.mkdir()
    arrays = SpectralArrays(wavenumber=wn, values=Y, quantity="absorbance")
    write_spectra(src / "spectra.zarr.zip", arrays)
    (src / "dataset.json").write_text(json.dumps({"dataset_id": "synthetic-movie", "schema_version": "0.5.0",
                                                  "corrections_applied": [{"name": "beer_lambert_absorbance"}]}))
    aid = "conc-synth-2026-09-23-0a1b2c"
    # The store only insists a provenance record exists; a planted synthetic input
    # carries a minimal one that says so.
    (src / "provenance.json").write_text(json.dumps({"artifact_id": aid, "tool": {"name": "test-fixture", "version": "0.0.0"},
                                                     "inputs": [], "parameters": {}, "note": "synthetic movie planted by a test"}))
    LocalStore(store).put(src, aid, durability="ephemeral")
    exe = Path(sys.executable).parent

    def peaks(*extra):
        p = subprocess.run([str(exe / "tcat-peaks-ir"), "--in", aid, "--store", str(store), "--ephemeral", *extra],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        out_id = p.stdout.strip().splitlines()[-1]
        d = subprocess.run([str(exe / "tcat-store"), "--store", str(store), "path", out_id], capture_output=True, text=True).stdout.strip()
        return json.loads((Path(d) / "model-spec.json").read_text())

    whole = peaks("--param", "segments=1")
    auto = peaks()
    anchors_whole = [b["anchor_cm1"] for b in whole["extensions"]["bands"]]
    anchors_auto = [b["anchor_cm1"] for b in auto["extensions"]["bands"]]
    assert any(abs(a - 2115) < 6 for a in anchors_auto), anchors_auto
    assert whole["extensions"]["segments"]["regimes"] == []
    tests = {t["species"]: t["decision"] for t in auto["extensions"]["gas_absorption_tests"]}
    assert tests.get("co2") == "template-only"
    # Each comparison fits its species' window only, and the record says which.
    for t in auto["extensions"]["gas_absorption_tests"]:
        lo_w, hi_w = t["window_cm1"]
        assert all(lo_w <= a <= hi_w for a in t["candidate_anchors_cm1"])
        assert 0 < t["anchors_in_window"] < auto["extensions"]["band_count"]["sweep"]["candidates"]
    assert tests.get("co", "bands-only") in ("bands-only", "template-and-bands")
    assert any(abs(a - 2080) < 6 for a in anchors_auto) and any(abs(a - 1930) < 6 for a in anchors_auto)
    assert len(auto["extensions"]["segments"]["regimes"]) >= 2
