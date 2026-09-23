"""``tcat-peaks-ir``: which bands can this time series of spectra support?

One CLI implementing the declared tool ``tcat-peaks``. Reads a 2-D absorbance
dataset (the Zarr container ``tcat-calibrate-ir`` emits), applies a per-frame
baseline, and runs Gunnar Sly's PCA-saliency discovery through the library
``tcat_spectra``; what it MINTS is a band ``model-spec`` -- the anchors with
their bounds and line shape -- because a band list is the hypothesis a per-frame
fit is conditioned on, and the framework's rule is that hypotheses are
model-spec artifacts (never parameters, never registry names).

Every hyperparameter is hashed: the anchor list is a discrete function of all of
them, and a re-run under a different lag or threshold is a different claim.
Discovery is not differentiated; its sensitivity is measured by re-running.

The contract obligations -- one id on stdout, deterministic ids, ``--dry-run``
writes nothing, atomic commit, a provenance record -- are carried by the SDK's
``Tool``. What is here is the three things only this spoke knows: its flags,
which of them enter the hash, and what to write.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
from pathlib import Path

import numpy as np

from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point

from tcat_peaks_ir import __version__

SPOKE = "tcat-peaks-ir"
DECLARED = "tcat-peaks"

METHODS = ("pca-saliency",)
BASELINES = ("none", "rubberband", "asls")

#: Hashed parameters and their defaults. Numbers are canonicalised to float / int
#: so `--param lag=10` and `--param lag=10.0` cannot fork an id.
DEFAULTS: dict[str, object] = {
    "gas": "auto",
    "count": "prominence",
    "explained_variance": 0.999,
    "lag": 10,
    "r_threshold": 0.1,
    "r_power": 2.0,
    "min_separation_cm1": 20.0,
    "prominence_fraction": 0.1,
    "baseline": "rubberband",
    "eta": 0.5,
    "centre_drift": 0.25,
    "fwhm_ceiling": 2.0,
    "fwhm_floor": 1.0,
}
ASLS_DEFAULTS = {"baseline_lambda": 1e5, "baseline_p": 0.01, "baseline_iterations": 10}
INTEGERS = {"lag", "baseline_iterations"}
GAS_SPECIES = ("co", "co2")
COUNTS = ("prominence", "bic")
#: How close (cm-1) a picked anchor must sit to a branch maximum, over the gas
#: temperature range, to be read as that species' wing rather than a band.
GAS_TOLERANCE_CM1 = 8.0
GAS_T_RANGE = (300.0, 600.0)
BIC_FRAMES = 24
OPTIONAL_WINDOWS = ("frames", "window_cm1")


def _arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--method", default=None, choices=METHODS,
                   help="discovery method from the hub's peak-methods registry (required; "
                        "also settable as --param method=...)")


def _num(name: str, value):
    """Canonicalise a number so `lag=10` and `lag=10.0` share an id. A value that
    is not a number is kept as given and refused when the tool RUNS: a dry run
    must still compute an id for it (contract rule 3), which tcat-conform probes."""
    try:
        return int(value) if name in INTEGERS else float(value)
    except (TypeError, ValueError):
        return value


def _hashed(args, params: dict) -> dict:
    """Everything that changes the anchor list, and nothing that does not.

    Canonicalisation only; every refusal lives in ``_validate`` so a dry run can
    compute an id for any value (contract rule 3). AsLS hyperparameters enter the
    hash only when asls reads them.
    """
    out = dict(params)
    # pca-saliency is the only method the registry holds, so it is the default;
    # hashed either way, so a second method cannot collide with it.
    out["method"] = out.get("method") or args.method or METHODS[0]
    for name, default in DEFAULTS.items():
        value = out.get(name, default)
        out[name] = value if isinstance(default, str) else _num(name, value)
    if out["baseline"] == "asls":
        for name, default in ASLS_DEFAULTS.items():
            out[name] = _num(name, out.get(name, default))
    return out


def _validate(P: dict) -> None:
    if P["method"] not in METHODS:
        raise ToolError(f"method={P['method']!r} is not one this implementation knows; known: {METHODS}")
    for name in DEFAULTS.keys() | ASLS_DEFAULTS.keys():
        if name in P and name not in ("baseline", "gas", "count") and not isinstance(P[name], (int, float)):
            raise ToolError(f"--param {name}={P[name]!r} is not a number")
    if P["count"] not in COUNTS:
        raise ToolError(f"count={P['count']!r}; known: {COUNTS}")
    g = str(P["gas"])
    if g not in ("auto", "none") and not set(g.split(",")) <= set(GAS_SPECIES):
        raise ToolError(f"gas={g!r}; use auto, none, or a comma list from {GAS_SPECIES}")
    if P["baseline"] not in BASELINES:
        raise ToolError(f"baseline={P['baseline']!r}; known here: {BASELINES} (joint-spline belongs to the "
                        "band fit, where there are bands to join it to)")
    if P["centre_drift"] >= 0.5:
        raise ToolError("centre_drift must be < 0.5, or adjacent centre boxes could overlap and the fit's "
                        "ordering guarantee is lost")
    for name in ASLS_DEFAULTS:
        if name in P and P["baseline"] != "asls":
            raise ToolError(f"{name} applies to baseline=asls only (baseline is {P['baseline']!r})")
    for name in OPTIONAL_WINDOWS:
        if name in P:
            _parse_window(name, P[name])


def _parse_window(name: str, text) -> tuple[float, float]:
    try:
        lo, hi = str(text).split(":")
        lo, hi = float(lo), float(hi)
    except ValueError:
        raise ToolError(f"{name} must be 'lo:hi', got {text!r}")
    if not lo < hi:
        raise ToolError(f"{name}: lo must be < hi, got {text!r}")
    return lo, hi


def _read_document(directory: Path) -> dict:
    for name in ("dataset.json", "document.json"):
        if (directory / name).exists():
            return json.loads((directory / name).read_text(encoding="utf-8"))
    hits = [p for p in sorted(directory.glob("*.json")) if p.name != "provenance.json"]
    for p in hits:
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(k in d for k in ("dataset_id", "calibration_id", "spec_id")):
            return d
    raise ToolError(f"{directory}: no dataset document found")


def _select(arrays, params: dict):
    """Apply the optional frame and wavenumber windows."""
    frames = np.arange(arrays.values.shape[0])
    wn_mask = np.ones(arrays.wavenumber.shape[0], bool)
    if "frames" in params:
        lo, hi = _parse_window("frames", params["frames"])
        frames = frames[(frames >= lo) & (frames <= hi)]
    if "window_cm1" in params:
        lo, hi = _parse_window("window_cm1", params["window_cm1"])
        wn_mask = (arrays.wavenumber >= lo) & (arrays.wavenumber <= hi)
    if frames.size < 3 or wn_mask.sum() < 3:
        raise ToolError("the frame or wavenumber window leaves too little to decompose")
    return frames, wn_mask


def _peaks(ctx: RunContext) -> None:
    _validate(ctx.parameters)
    from tcat_data import validate_model_spec
    from tcat_spectra.baseline import correct_frames
    from tcat_spectra.container import find_spectra_file, read_spectra, write_arrays
    from tcat_spectra.decompose import find_anchors, nearest_distances, saliency

    document = _read_document(ctx.input_path(0))
    if "dataset_id" not in document:
        raise ToolError("input 0 must be a dataset (the 2-D absorbance container); got a "
                        + ("calibration" if "calibration_id" in document else "model-spec" if "spec_id" in document else "document of unknown kind"))
    arrays = read_spectra(find_spectra_file(ctx.input_path(0)))
    if arrays.quantity != "absorbance":
        raise ToolError(f"input 0 holds {arrays.quantity!r}, not absorbance. Run tcat-calibrate-ir "
                        "--param sensor_model=ir-absorbance first: the decomposition assumes the quantity "
                        "linear in concentration.")
    P = ctx.parameters
    frames, wn_mask = _select(arrays, P)
    wn = arrays.wavenumber[wn_mask]
    X = arrays.values[np.ix_(frames, np.flatnonzero(wn_mask))]

    hyper = {}
    if P["baseline"] == "asls":
        hyper = {"lam": P["baseline_lambda"], "p": P["baseline_p"], "n_iter": P["baseline_iterations"]}
    Xc = correct_frames(X, P["baseline"], **hyper)
    ctx.log(f"{X.shape[0]} frames x {X.shape[1]} wavenumbers, baseline={P['baseline']}")

    sal = saliency(Xc, explained_variance=P["explained_variance"], lag=P["lag"],
                   r_threshold=P["r_threshold"], r_power=P["r_power"])
    anchors = find_anchors(wn, sal.values, min_separation=P["min_separation_cm1"],
                           prominence_fraction=P["prominence_fraction"])
    sal_anchors_all = anchors.copy()
    if anchors.size == 0:
        raise ToolError("no anchor passed the prominence floor; nothing to emit. A spec with no bands "
                        "would mint a hypothesis that says nothing.")
    k = sal.decomposition.loadings.shape[1]
    ctx.log(f"{k} components at {P['explained_variance']:.4f} variance; |r|>{P['r_threshold']} kept "
            f"{int(sal.kept.sum())}; {len(anchors)} anchors: {np.round(anchors, 1).tolist()}")

    # --- gas-phase species: an anchor at a P or R branch maximum is a wing of one
    # species, not a band of its own. Absorb such anchors into a template.
    from tcat_spectra.gas import branch_maxima, isolation

    gas_species, absorbed = [], {}
    wanted = GAS_SPECIES if P["gas"] == "auto" else () if P["gas"] == "none" else tuple(str(P["gas"]).split(","))
    for s in wanted:
        hits = []
        for T in np.linspace(GAS_T_RANGE[0], GAS_T_RANGE[1], 7):
            for m in branch_maxima(s, T=float(T)):
                hits += [float(a) for a in anchors if abs(a - m) <= GAS_TOLERANCE_CM1]
        hits = sorted(set(hits))
        if P["gas"] != "auto" or len(hits) >= 1:
            gas_species.append({"species": s, "absorbed_anchors_cm1": hits, "T_bounds": [250.0, 800.0],
                                "width_bounds": [2.0, 16.0]})
            absorbed.update({h: s for h in hits})
    if absorbed:
        anchors = np.array([a for a in anchors if float(a) not in absorbed])
        ctx.log(f"gas species {[g['species'] for g in gas_species]} absorb anchors "
                f"{sorted(absorbed)}; {len(anchors)} surface bands remain")
    if anchors.size == 0 and not gas_species:
        raise ToolError("no anchor survived; nothing to emit")

    # --- band count by BIC (optional): fit sampled frames with the k most salient
    # anchors, k = 1..len(anchors), plus the gas templates; keep the k that minimises BIC.
    bic_table = None
    if P["count"] == "bic" and sal_anchors_all.size > 1:
        from tcat_spectra.bandfit import GasTemplates, fit_frames_trf
        from tcat_spectra.noise import estimate as estimate_noise

        # Candidates are EVERY saliency anchor, absorbed wings included: a wing may
        # carry surface intensity as well (2115 cm-1 is the case in point), and BIC,
        # not the absorption rule, decides whether a band there earns its parameters.
        candidates = sal_anchors_all
        sal_at_all = np.array([sal.values[int(np.argmin(np.abs(wn - a)))] for a in candidates])
        order = np.argsort(-sal_at_all)
        sample = np.linspace(0, X.shape[0] - 1, BIC_FRAMES).astype(int)
        try:
            nm = estimate_noise(arrays.values[np.ix_(frames, np.flatnonzero(wn_mask))])
            sigma, rho = nm.sigma, float(np.exp(-1.0 / nm.correlation_length)) if nm.correlation_length > 0 else 0.0
        except ValueError:
            sigma, rho = None, 0.0
        gas_t = GasTemplates(tuple(g["species"] for g in gas_species)) if gas_species else None
        bic_table = []
        for k in range(1, len(candidates) + 1):
            sub = np.sort(candidates[order[:k]])
            fits = fit_frames_trf(wn, Xc[sample], sub, eta=P["eta"], centre_drift=P["centre_drift"],
                                  fwhm_ceiling=P["fwhm_ceiling"], fwhm_floor=P["fwhm_floor"], gas=gas_t,
                                  sigma=sigma, rho=rho)
            n_par = 3 * k + (3 * gas_t.n if gas_t else 0)
            chi2 = float(sum(f.chi2 if f.chi2 is not None else float((f.residual ** 2).sum()) for f in fits))
            n_obs = len(sample) * len(wn)
            bic = chi2 + n_par * len(sample) * np.log(n_obs)   # each frame has its own parameters
            bic_table.append({"k": k, "anchors_cm1": sub.round(1).tolist(), "chi2": chi2, "bic": float(bic),
                              "chi2_per_n": chi2 / n_obs})
        best = min(bic_table, key=lambda r: r["bic"])
        anchors = np.sort(np.array([a for a in sal_anchors_all if any(abs(a - b) < 0.6 for b in best["anchors_cm1"])]))
        ctx.log("BIC over the band count: " + ", ".join(f"k={r['k']}: {r['bic']:.0f}" for r in bic_table)
                + f" -> k = {best['k']}")

    d = nearest_distances(anchors)
    y_max = float(Xc.max())
    sal_at = np.array([sal.values[int(np.argmin(np.abs(wn - a)))] for a in anchors])
    tags = [f"{a:.0f}" for a in anchors]
    free = []
    for i, a in enumerate(anchors):
        free.append({"name": f"mu_{tags[i]}", "units": "cm-1",
                     "bounds": [float(a - P["centre_drift"] * d[i]), float(a + P["centre_drift"] * d[i])]})
    for i, a in enumerate(anchors):
        free.append({"name": f"h_{tags[i]}", "units": "1", "bounds": [0.0, y_max]})
    for i, a in enumerate(anchors):
        free.append({"name": f"w_{tags[i]}", "units": "cm-1",
                     "bounds": [float(P["fwhm_floor"]), float(P["fwhm_ceiling"] * d[i])]})
    for g in gas_species:
        free.append({"name": f"a_gas_{g['species']}", "units": "1", "bounds": [0.0, y_max]})
    if gas_species:
        # One rotational temperature for every gas species: they share the cell, and a
        # buried envelope left with its own T runs to the ceiling and becomes a pedestal.
        free.append({"name": "T_gas", "units": "K", "bounds": gas_species[0]["T_bounds"]})
    for g in gas_species:
        free.append({"name": f"width_gas_{g['species']}", "units": "cm-1", "bounds": g["width_bounds"]})

    derivation = (f"{P['method']}: gas {P['gas']}, count {P['count']}, explained_variance {P['explained_variance']}, lag {P['lag']}, "
                  f"|r|>{P['r_threshold']} (power {P['r_power']}), separation {P['min_separation_cm1']} cm-1, "
                  f"prominence {P['prominence_fraction']} x median, baseline {P['baseline']}"
                  + (f", frames {P['frames']}" if "frames" in P else "")
                  + (f", window {P['window_cm1']} cm-1" if "window_cm1" in P else ""))
    spec = {
        "schema_version": document.get("schema_version", "0.5.0"),
        "spec_id": f"ir-bands-{document['dataset_id']}",
        "family": "generated",
        "name": f"{len(anchors)} pseudo-Voigt bands" + (f" + {len(gas_species)} gas species" if gas_species else "") + f" discovered in {document['dataset_id']}",
        "description": ("Anchor wavenumbers where the time series of spectra carries time-correlated "
                        "variance, with per-band boxes from the nearest-neighbour spacing. Found without any "
                        "chemical input: a saliency responds to CHANGE, so a species at constant concentration "
                        "is absent from this list by construction, and a principal component is not a species."),
        "derivation": derivation,
        "parameter_transform": "none",
        "free_parameters": free,
        # A full provenance RECORD (the model-spec schema refs provenance.schema.json):
        # the same shape the SDK writes beside the artifact, so a reader of the
        # spec alone can see what produced it.
        "provenance": {
            "artifact_id": ctx.artifact_id,
            # version is the CONTRACT semver, as the schema's pattern requires; the
            # digest that identifies the code travels in source_digest, as the SDK writes it.
            "tool": {"name": DECLARED, "version": __version__, "spoke": SPOKE,
                     "source_digest": PEAKS.identity.digest, "git_sha": PEAKS.identity.git_sha(),
                     "conforming": True, "libraries": PEAKS.identity.libraries_record()},
            "inputs": list(ctx.inputs),
            "parameters": dict(ctx.parameters),
            "data_schema_version": document.get("schema_version", "0.5.0"),
            "autonomy_level": "A1",
            "durability": ctx.durability,
            "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": platform.node() or "unknown",
            "notes": f"Generated from dataset {document['dataset_id']} ({ctx.inputs[0]}) by {SPOKE}.",
        },
        "access_status": document.get("access_status", "internal"),
        "license": document.get("license", "proprietary"),
        "notes": ("Heights are bounded above by the analysed frames' maximum absorbance here and by each FRAME's "
                  "maximum in the fit, which a spec cannot know. Packing order [centres, heights, fwhms]."),
        "extensions": {
            "gas_species": gas_species,
            # The envelope most isolated from the surface bands sets the run's temperature
            # (tcat-calibrate gas_temperature=resolved); it is one T for every species.
            **({"gas_temperature": {"mode": "resolved",
                                    "from": max((g["species"] for g in gas_species),
                                                key=lambda s: isolation(s, anchors))}} if gas_species else {}),
            "band_count": {"method": P["count"], **({"bic": bic_table} if bic_table else {})},
            "lineshape": {"profile": "pseudo_voigt", "eta": P["eta"],
                          "area_formula": "[eta*sqrt(pi)/(2 sqrt(ln 2)) + (1-eta)*pi/2] * height * fwhm"},
            "bounds_rule": {"centre_drift": P["centre_drift"], "fwhm_ceiling": P["fwhm_ceiling"],
                            "fwhm_floor": P["fwhm_floor"], "height": "frame maximum"},
            "bands": [{"anchor_cm1": float(a), "nearest_neighbour_cm1": float(d[i]),
                       "saliency": float(sal_at[i])} for i, a in enumerate(anchors)],
            "decomposition": {"n_components": int(k),
                              "explained_variance_ratio": sal.decomposition.evr.tolist(),
                              "lag_autocorrelation": sal.r.tolist(),
                              "kept": sal.kept.astype(int).tolist(),
                              "weights": sal.weights.tolist()},
            "analysed": {"n_frames": int(X.shape[0]), "n_wavenumbers": int(X.shape[1]),
                         "frame_first": int(frames[0]), "frame_last": int(frames[-1])},
        },
    }
    report = validate_model_spec(spec)
    errors = [e for e in getattr(report, "errors", []) ] if hasattr(report, "errors") else []
    if errors:
        raise ToolError("the emitted spec does not validate: " + "; ".join(map(str, errors))[:800])

    (ctx.workdir / "model-spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    write_arrays(ctx.workdir / "saliency.zarr.zip",
                 {"wavenumber_cm-1": wn, "saliency": sal.values,
                  "scores": sal.decomposition.scores, "loadings": sal.decomposition.loadings,
                  "frames": frames},
                 {"what": "S(nu) and the decomposition it was built from; frames/loadings in the analysed window"})
    ctx.log(f"wrote model-spec.json ({len(anchors)} bands) and saliency.zarr.zip")


def _name(args, inputs) -> str:
    return "bands"


PEAKS = Tool(
    spoke=SPOKE,
    version=__version__,
    libraries=("tcat_spectra",),
    name=DECLARED,
    prefix="band",
    help="Locate the bands a time series of IR spectra supports (PCA saliency) and emit them as a model-spec.",
    run=_peaks,
    min_inputs=1,
    max_inputs=1,
    add_arguments=_arguments,
    hashed_parameters=_hashed,
    artifact_name=_name,
    default_durability="durable",
    notes="tcat-peaks-ir. Input: a 2-D absorbance dataset from tcat-calibrate-ir. Output: a band model-spec.",
)

peaks_main = entry_point(PEAKS)
