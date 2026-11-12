"""One band on an otherwise empty window: the case the discovery was never run on.

Three defects met there. A lone anchor has no neighbour, so boxes sized from its
nearest distance were `[c, c]` and `[1.0, 0.0]`, and `count=bic` -- correctly choosing
one band -- wrote exactly that. The default prominence floor is a fraction of the
MEDIAN saliency, which on a sparse spectrum is the noise level, so ripples came back
as anchors. And the specification carried the machine's name and a wall-clock time, so
two runs of one computation differed in bytes under one id.

Every number here is invented: one pseudo-Voigt band, Gaussian noise.
"""

from __future__ import annotations

import contextlib
import io
import json
import platform
from pathlib import Path

import numpy as np
import pytest

from tcat_spectra.container import SpectralArrays, write_spectra
from tcat_spectra.lineshape import profiles
from tcat_tool.sdk.store import LocalStore

from tcat_peaks_ir.cli import PEAKS

MOVIE = "conc-oneband-2026-01-01-0a1b2c"
CENTRE, WIDTH = 2072.0, 24.0


def _plant(root: Path, noise: float = 2e-4) -> LocalStore:
    """A store holding one absorbance movie: a quiet lead-in, then one band that rises and falls."""
    rng = np.random.default_rng(11)
    wn = np.linspace(2190.0, 1950.0, 121)
    height = np.concatenate([np.zeros(24), 0.04 * np.sin(np.linspace(0.2, np.pi - 0.2, 60)) ** 2 + 0.01])
    Y = np.stack([np.asarray(profiles(wn, np.array([CENTRE, h, WIDTH]), 0.5)).sum(axis=1) for h in height])
    Y += noise * rng.standard_normal(Y.shape)
    src = root / "abs"
    src.mkdir(parents=True)
    write_spectra(src / "spectra.zarr.zip", SpectralArrays(wavenumber=wn, values=Y, quantity="absorbance"))
    (src / "dataset.json").write_text(json.dumps({
        "dataset_id": "one-band-movie", "schema_version": "0.9.0", "access_status": "public",
        "license": "CC-BY-4.0", "corrections_applied": [{"name": "beer_lambert_absorbance"}]}))
    # The store only insists a provenance record exists; a planted input carries a
    # minimal one that says what it is.
    (src / "provenance.json").write_text(json.dumps({
        "artifact_id": MOVIE, "tool": {"name": "test-fixture", "version": "0.0.0"},
        "inputs": [], "parameters": {}, "note": "one-band movie planted by a test"}))
    store = LocalStore(root / "store")
    store.put(src, MOVIE, durability="ephemeral")
    return store


def _peaks(store: LocalStore, *extra) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = PEAKS.main(["--in", MOVIE, "--store", str(store.root), "--param", "method=pca-saliency", *extra])
    return rc, out.getvalue().strip(), err.getvalue()


def _spec(store: LocalStore, artifact_id: str) -> dict:
    return json.loads((Path(store.get(artifact_id)) / "model-spec.json").read_text())


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return _plant(tmp_path_factory.mktemp("one-band"))


@pytest.fixture(scope="module")
def lone(store):
    """Discovery that keeps one band: the prominence floor relative to the maximum."""
    rc, artifact_id, err = _peaks(store, "--param", "prominence_reference=max")
    assert rc == 0, err
    return artifact_id, _spec(store, artifact_id)


def test_a_lone_anchors_boxes_have_room_and_come_from_the_declared_spacing(lone):
    from tcat_spectra.decompose import LONE_BAND_SPACING_CM1 as D

    _, spec = lone
    (band,) = spec["extensions"]["bands"]
    anchor = band["anchor_cm1"]
    assert abs(anchor - CENTRE) < 3.0
    free = {f["name"].split("_")[0]: f.get("bounds") for f in spec["free_parameters"]}
    assert free["mu"] == [anchor - 0.25 * D, anchor + 0.25 * D]
    assert free["w"] == [1.0, 2.0 * D]
    for name in ("mu", "w"):
        lo, hi = free[name]
        assert lo < hi, f"{name}: [{lo}, {hi}] is a box no fit can use"
    # A height carries no bounds: the band fit bounds it by each frame's maximum, and a
    # number here would be read downstream as a cap.
    assert free["h"] is None
    # The rule is written where a reader of the specification will look for it.
    assert band["spacing_cm1"] == D and band["nearest_neighbour_cm1"] is None
    assert spec["extensions"]["bounds_rule"]["lone_band_spacing_cm1"] == D


def test_bic_choosing_one_band_writes_boxes_a_fit_can_use(tmp_path):
    """The route the defect was found on: the median floor passes several anchors,
    `count=bic` correctly keeps ONE of them, and the specification it then wrote had
    `mu` bounds `[c, c]` and `w` bounds `[1.0, 0.0]`. (A noisier movie than the other
    tests use, so that no second band can earn its parameters and BIC settles on one.)"""
    from tcat_spectra.decompose import LONE_BAND_SPACING_CM1 as D

    store = _plant(tmp_path, noise=1e-3)
    rc, artifact_id, err = _peaks(store, "--param", "count=bic")
    assert rc == 0, err
    spec = _spec(store, artifact_id)
    table = spec["extensions"]["band_count"]["bic"]
    assert len(table) > 1, "the median floor passed one anchor only; BIC had nothing to decide"
    assert min(table, key=lambda row: row["bic"])["k"] == 1
    (band,) = spec["extensions"]["bands"]
    free = {f["name"].split("_")[0]: f.get("bounds") for f in spec["free_parameters"]}
    assert free["mu"] == [band["anchor_cm1"] - 0.25 * D, band["anchor_cm1"] + 0.25 * D]
    assert free["w"] == [1.0, 2.0 * D]


def test_boxes_with_no_room_are_refused_by_name_and_nothing_is_minted(store):
    """centre_drift=0 asks for centre boxes of zero width. Refused where the boxes are
    made, naming the parameters; gated, so no specification reaches the store."""
    before = sorted(store.iter_ids(prefix="band"))
    rc, out, err = _peaks(store, "--param", "prominence_reference=max", "--param", "centre_drift=0")
    assert rc == 2 and out == ""
    assert "`mu_2072`" in err and "centre_drift=0" in err and "lower < upper" in err
    assert sorted(store.iter_ids(prefix="band")) == before


def test_the_median_floor_is_still_the_default_and_still_returns_noise_anchors_here(store, lone):
    """The default is unchanged on purpose (changing it would change every existing
    anchor list), and on a sparse spectrum it returns ripples. Pinned from both sides,
    so the default cannot move, and the option cannot stop working, unnoticed."""
    rc, artifact_id, err = _peaks(store)
    assert rc == 0, err
    default = [b["anchor_cm1"] for b in _spec(store, artifact_id)["extensions"]["bands"]]
    assert any(abs(a - CENTRE) < 3.0 for a in default)
    assert len(default) > 1, "the median floor no longer passes noise here; the default changed"

    rc, explicit, err = _peaks(store, "--param", "prominence_reference=median", "--dry-run")
    assert rc == 0 and explicit == artifact_id, "the default is not the median rule"

    assert len(lone[1]["extensions"]["bands"]) == 1
    assert "x max" in lone[1]["derivation"] and "x median" in _spec(store, artifact_id)["derivation"]


def test_the_prominence_reference_is_hashed_and_an_unknown_one_is_refused_by_name(store, lone):
    rc, median_id, _ = _peaks(store, "--dry-run")
    rc2, max_id, _ = _peaks(store, "--param", "prominence_reference=max", "--dry-run")
    assert rc == rc2 == 0 and median_id != max_id and max_id == lone[0]
    rc, out, err = _peaks(store, "--param", "prominence_reference=mean")
    assert rc == 2 and out == "" and "prominence_reference='mean'" in err


def test_the_specification_names_no_machine_and_no_clock(store, lone, tmp_path):
    """A machine name in a record that syncs between institutions, and a wall-clock
    time in the bytes of a deterministic artifact. Neither belongs in the document:
    its provenance is the artifact's own id, and the record the SDK writes beside it
    carries the identity of the code that ran."""
    artifact_id, spec = lone
    assert spec["provenance"] == artifact_id
    text = (Path(store.get(artifact_id)) / "model-spec.json").read_text()
    node = platform.node()
    assert not node or node not in text
    assert '"host"' not in text and '"created_at"' not in text

    tool = json.loads((Path(store.get(artifact_id)) / "provenance.json").read_text())["tool"]
    assert (tool["name"], tool["version"], tool["spoke"]) == (PEAKS.name, PEAKS.version, "tcat-peaks-ir")
    assert tool["source_digest"] == PEAKS.identity.digest

    # One computation, run again in another store: the same id and the same bytes.
    again = _plant(tmp_path)
    rc, second_id, err = _peaks(again, "--param", "prominence_reference=max")
    assert rc == 0 and second_id == artifact_id, err
    for name in ("model-spec.json", "saliency.zarr.zip"):
        assert (Path(again.get(second_id)) / name).read_bytes() == (Path(store.get(artifact_id)) / name).read_bytes(), name


def test_a_library_failure_is_a_refusal_naming_the_cause(store, monkeypatch):
    from tcat_spectra import decompose

    def broken(*a, **k):
        raise ValueError("a library cannot use this input")

    monkeypatch.setattr(decompose, "saliency", broken)
    rc, out, err = _peaks(store, "--param", "prominence_reference=max", "--param", "lag=11")
    assert rc == 2 and out == "" and "ValueError: a library cannot use this input" in err
    assert "Traceback" not in err
