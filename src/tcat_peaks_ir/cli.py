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
import json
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
    # `bic` since 0.2.0 (contract 0.10.0): a model comparison decides the count. The
    # prominence floor alone returned every ripple a sparse spectrum carries.
    "count": "bic",
    # `auto`: split the run into regimes at the change points of its leading time
    # traces and discover in each, so a species present in one regime only is not
    # outvoted by the others; an integer caps the number of regimes; 1 is the
    # whole-run discovery of the source walkthrough.
    "segments": "auto",
    "explained_variance": 0.999,
    "lag": 10,
    "r_threshold": 0.1,
    "r_power": 2.0,
    "min_separation_cm1": 20.0,
    "prominence_fraction": 0.1,
    # What the prominence floor is a fraction OF. `median` is the source
    # walkthrough's rule and the default. `max` (a floor relative to the strongest
    # feature) suits a sparse spectrum, where the median saliency is the noise
    # level; measured on synthetic data with a shoulder at about a fifth of the
    # main band's height and a weak band at under a tenth, it missed both, so it is
    # kept by name only (tcat_spectra.decompose).
    "prominence_reference": "median",
    "baseline": "rubberband",
    "eta": 0.5,
    "centre_drift": 0.25,
    "fwhm_ceiling": 2.0,
    "fwhm_floor": 1.0,
}
ASLS_DEFAULTS = {"baseline_lambda": 1e5, "baseline_p": 0.01, "baseline_iterations": 10}
INTEGERS = {"lag", "baseline_iterations", "segments"}
GAS_SPECIES = ("co", "co2")
COUNTS = ("prominence", "bic")
PROMINENCE_REFERENCES = ("median", "max")
#: The hashed parameters whose values are names, not numbers.
NAMED = ("baseline", "gas", "count", "segments", "prominence_reference")
#: How close (cm-1) a picked anchor must sit to a branch maximum, over the gas
#: temperature range, to be a CANDIDATE wing of that species. Position alone
#: cannot tell a wing from a band that happens to sit there (a Pd+ carbonyl at
#: 2115 cm-1 sits 3 cm-1 from the CO P maximum at 395 K), so a candidate is
#: absorbed only when the template ALONE fits the sampled frames better by BIC
#: than the template plus a band there -- the same comparison for every species
#: and every material.
GAS_TOLERANCE_CM1 = 8.0
GAS_T_RANGE = (300.0, 600.0)
#: The gas width box every template is fitted in (FWHM, cm-1).
GAS_WIDTH_BOUNDS = (2.0, 16.0)
#: Each species' BIC comparison fits only the wavenumbers its envelope can reach --
#: where the envelope at the hottest temperature searched and the widest width allowed
#: exceeds GAS_WINDOW_FLOOR of its maximum -- plus GAS_WINDOW_MARGIN_CM1, and only the
#: anchors inside. A band outside that window cannot change which of the three models
#: fits the window better, and fitting every anchor across the whole spectrum made this
#: step ~570 s of a ~620 s discovery on a noisy movie (27 anchors). Constants of the name.
GAS_WINDOW_FLOOR = 1e-3
GAS_WINDOW_MARGIN_CM1 = 20.0
BIC_FRAMES = 24
#: The BIC sweep over the band count stops once BIC has risen at this many
#: consecutive k beyond the best so far. Candidates enter in saliency order, so past
#: the minimum each further band is mostly noise; on a noisy movie the full sweep
#: refitted every anchor above the floor (27 on the regime test, the largest fit with
#: 27 bands) and discovery went from about a minute to 37. A constant of the name:
#: it changes what `count=bic` returns only when BIC falls again after this many rises.
BIC_PATIENCE = 3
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
    if out["segments"] != "auto":
        out["segments"] = _num("segments", out["segments"])          # a count; 1 = whole run
    if out["baseline"] == "asls":
        for name, default in ASLS_DEFAULTS.items():
            out[name] = _num(name, out.get(name, default))
    return out


def _validate(P: dict) -> None:
    if P["method"] not in METHODS:
        raise ToolError(f"method={P['method']!r} is not one this implementation knows; known: {METHODS}")
    for name in DEFAULTS.keys() | ASLS_DEFAULTS.keys():
        if name in P and name not in NAMED and not isinstance(P[name], (int, float)):
            raise ToolError(f"--param {name}={P[name]!r} is not a number")
    if P["count"] not in COUNTS:
        raise ToolError(f"count={P['count']!r}; known: {COUNTS}")
    if P["prominence_reference"] not in PROMINENCE_REFERENCES:
        raise ToolError(f"prominence_reference={P['prominence_reference']!r}; known: {PROMINENCE_REFERENCES}")
    seg = P["segments"]
    if seg != "auto" and not (isinstance(seg, (int, float)) and float(seg).is_integer() and seg >= 1):
        raise ToolError(f"segments={seg!r}; auto or an integer >= 1")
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
    """The tool body. A library failure -- the spectra library raises ValueError and
    KeyError for an input it cannot use -- leaves as a ToolError naming the cause
    (exit 2, no traceback, nothing minted)."""
    try:
        _discover(ctx)
    except ToolError:
        raise
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise ToolError(f"cannot discover bands in {ctx.inputs[0]}: {type(exc).__name__}: {exc}") from exc


def _discover(ctx: RunContext) -> None:
    _validate(ctx.parameters)
    from tcat_data import validate_model_spec
    from tcat_spectra.baseline import correct_frames
    from tcat_spectra.container import find_spectra_file, read_spectra, write_arrays
    from tcat_spectra.decompose import (LONE_BAND_SPACING_CM1, band_spacing, find_anchors, saliency,
                                        width_spacing)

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
                           prominence_fraction=P["prominence_fraction"],
                           prominence_reference=P["prominence_reference"])
    k = sal.decomposition.loadings.shape[1]
    ctx.log(f"{k} components at {P['explained_variance']:.4f} variance; |r|>{P['r_threshold']} kept "
            f"{int(sal.kept.sum())}; {len(anchors)} whole-run anchors: {np.round(anchors, 1).tolist()}")

    # --- the noise model, for every model comparison below (gas absorption, band count).
    from tcat_spectra.noise import estimate as estimate_noise
    try:
        nm = estimate_noise(arrays.values[np.ix_(frames, np.flatnonzero(wn_mask))])
        sigma, rho = nm.sigma, float(np.exp(-1.0 / nm.correlation_length)) if nm.correlation_length > 0 else 0.0
    except ValueError:
        sigma, rho = None, 0.0
    sample = np.linspace(0, X.shape[0] - 1, BIC_FRAMES).astype(int)

    def width_boxes(band_anchors):
        """The width boxes the spec will carry: fwhm_floor to fwhm_ceiling times the
        CAPPED spacing (`width_spacing`), so the count is chosen under the boxes the
        band fit will use."""
        band_anchors = np.sort(np.asarray(band_anchors, float))
        return np.column_stack([np.full(len(band_anchors), float(P["fwhm_floor"])),
                                float(P["fwhm_ceiling"]) * width_spacing(band_anchors)])

    solver_outcomes = {}

    def bic_of(band_anchors, gas_t, rows=None, cols=None):
        """BIC of (bands + templates) on sampled frames (``rows``, default the run-wide
        sample), each frame its own parameters; on the wavenumber mask ``cols`` when
        given (a gas window), else the whole range."""
        from tcat_spectra.bandfit import fit_frames_trf
        rows = sample if rows is None else rows
        cols = np.ones(len(wn), bool) if cols is None else np.asarray(cols, bool)
        wn_c = wn[cols]
        band_anchors = np.sort(np.asarray(band_anchors, float))
        if band_anchors.size == 0 and gas_t is None:
            return float("inf"), float("nan")
        if band_anchors.size == 0:
            band_anchors = None
        fitted = band_anchors if band_anchors is not None else np.array([wn_c.mean()])
        fits = fit_frames_trf(wn_c, Xc[rows][:, cols], fitted,
                              eta=P["eta"], centre_drift=P["centre_drift"], fwhm_ceiling=P["fwhm_ceiling"],
                              fwhm_floor=P["fwhm_floor"], fwhm_bounds=width_boxes(fitted),
                              gas=gas_t, sigma=(None if sigma is None else sigma[cols]), rho=rho,
                              pins=({1: 0.0} if band_anchors is None else None))
        n_par = 3 * (0 if band_anchors is None else len(band_anchors)) + (gas_t.n_params if gas_t else 0)
        chi2 = float(sum(f.chi2 if f.chi2 is not None else float((f.residual ** 2).sum()) for f in fits))
        n_obs = len(rows) * int(cols.sum())
        # How the sampled frames were solved, for the record: a frame that did not
        # converge contributes an upper bound on its chi2, which can only count against
        # that model, so it is reported rather than dropped.
        solver_outcomes["not_converged"] = int(sum(not f.converged for f in fits))
        solver_outcomes["lsmr_after_svd_failure"] = int(sum(
            getattr(f, "trust_region_solver", "exact") != "exact" for f in fits))
        return float(chi2 + n_par * len(rows) * np.log(n_obs)), chi2 / n_obs

    # --- gas-phase species: an anchor at a P or R branch maximum is a wing of one
    # species, not a band of its own. Absorb such anchors into a template.
    from tcat_spectra.gas import branch_maxima, isolation

    # --- regimes: discover in each segment as well, and take the union. The whole-run
    # saliency weights every frame by its variance, so a species present in one
    # regime only can fall under the floor; a segment is where it is not outvoted.
    from tcat_spectra.decompose import segment_frames

    sal_value = {float(a): float(sal.values[int(np.argmin(np.abs(wn - a)))]) for a in anchors}
    found_in = {float(a): ["whole-run"] for a in anchors}
    segments_out = []
    if P["segments"] != 1:
        # Segment the absorbance as recorded, not the baseline-corrected matrix: a
        # rubberband envelope of noise is noisier than the noise, and regimes are
        # about where the spectrum moves, which a slow baseline drift barely does.
        segs = segment_frames(X, max_segments=(6 if P["segments"] == "auto" else int(P["segments"])))
        if len(segs) > 1:
            for (a0, a1) in segs:
                if a1 - a0 < max(3 * P["lag"], 12):
                    continue
                sal_s = saliency(Xc[a0:a1], explained_variance=P["explained_variance"], lag=P["lag"],
                                 r_threshold=P["r_threshold"], r_power=P["r_power"])
                anc_s = find_anchors(wn, sal_s.values, min_separation=P["min_separation_cm1"],
                                     prominence_fraction=P["prominence_fraction"],
                                     prominence_reference=P["prominence_reference"])
                label = f"frames {int(frames[a0])}-{int(frames[a1 - 1])}"
                segments_out.append({"frames": [int(frames[a0]), int(frames[a1 - 1])], "anchors_cm1": anc_s.round(2).tolist()})
                rows_s = np.linspace(a0, a1 - 1, min(BIC_FRAMES, a1 - a0)).astype(int)
                new_here = []
                for a in sorted(anc_s, key=lambda a: -float(sal_s.values[int(np.argmin(np.abs(wn - a)))])):
                    near = [b for b in sal_value if abs(b - float(a)) < P["min_separation_cm1"]]
                    v = float(sal_s.values[int(np.argmin(np.abs(wn - a)))])
                    if near:                                 # already known: note the regime
                        found_in[near[0]].append(label)
                        continue
                    # A regime anchor must EARN its three parameters by BIC on the frames it
                    # was found in: the prominence floor is relative, so a quiet regime
                    # otherwise contributes its noise peaks (measured: more than a dozen on a
                    # quiet pre-dose window). Before paying a refit, a cheap
                    # screen: the candidate's median height above its local surroundings
                    # over the regime's frames must clear a few sigma of the noise, or no
                    # band there can win BIC (measured: most of a discovery's run time was
                    # refits for candidates that fail this).
                    if sigma is not None:
                        k_a = int(np.argmin(np.abs(wn - a)))
                        lo_k, hi_k = max(k_a - 12, 0), min(k_a + 13, len(wn))
                        local = Xc[rows_s][:, lo_k:hi_k]
                        height = float(np.median(local[:, k_a - lo_k] - 0.5 * (local[:, 0] + local[:, -1])))
                        if height < 3.0 * float(sigma[k_a]):
                            continue
                    have = sorted(sal_value)
                    b0, _ = bic_of(have, None, rows_s)
                    b1, _ = bic_of(have + [float(a)], None, rows_s)
                    if b1 < b0:
                        sal_value[float(a)] = v; found_in[float(a)] = [label]; new_here.append(round(float(a), 1))
                if new_here:
                    ctx.log(f"regime {label}: anchors earning a band by BIC: {new_here}")
            anchors = np.array(sorted(sal_value))
            ctx.log(f"{len(segs)} regimes; union has {len(anchors)} anchors: {np.round(anchors, 1).tolist()}")
    sal_anchors_all = anchors.copy()
    if anchors.size == 0:
        raise ToolError("no anchor passed the prominence floor; nothing to emit. A spec with no bands "
                        "would mint a hypothesis that says nothing.")
    sal_lookup = lambda a: sal_value.get(float(a), float(sal.values[int(np.argmin(np.abs(wn - a)))]))  # noqa: E731

    from tcat_spectra.bandfit import GasTemplates

    gas_species, absorbed, absorption_tests = [], {}, []
    wanted = GAS_SPECIES if P["gas"] == "auto" else () if P["gas"] == "none" else tuple(str(P["gas"]).split(","))
    candidates = {}
    for sp in wanted:
        hits = []
        for T in np.linspace(GAS_T_RANGE[0], GAS_T_RANGE[1], 7):
            for m in branch_maxima(sp, T=float(T)):
                hits += [float(a) for a in anchors if abs(a - m) <= GAS_TOLERANCE_CM1]
        candidates[sp] = sorted(set(hits))
    declared = [sp for sp in wanted if P["gas"] != "auto" or candidates[sp]]
    from tcat_spectra.gas import SPECIES as _GAS_SPECIES, envelope as _envelope

    def gas_window(sp):
        nu0 = _GAS_SPECIES[sp]["nu0"]
        grid = np.linspace(nu0 - 400.0, nu0 + 400.0, 8001)
        env = np.asarray(_envelope(grid, sp, T=GAS_T_RANGE[1], width=GAS_WIDTH_BOUNDS[1]))
        reach = grid[env > GAS_WINDOW_FLOOR]
        return float(reach.min() - GAS_WINDOW_MARGIN_CM1), float(reach.max() + GAS_WINDOW_MARGIN_CM1)

    windows = {sp: gas_window(sp) for sp in declared}
    for sp in declared:
        hits = candidates[sp]
        lo_w, hi_w = windows[sp]
        cols = (wn >= lo_w) & (wn <= hi_w)
        if not cols.any():
            raise ToolError(f"gas={P['gas']!r} names {sp}, whose envelope ({lo_w:.0f}-{hi_w:.0f} cm-1) "
                            f"lies outside the measured range ({wn.min():.0f}-{wn.max():.0f} cm-1)")
        others = [a for a in anchors if float(a) not in hits and lo_w <= float(a) <= hi_w]
        # Templates for the species whose envelopes reach this window; another species
        # with no support here would be an amplitude the data cannot see.
        here = tuple(x for x in declared if windows[x][0] < hi_w and windows[x][1] > lo_w)
        templates = GasTemplates(here)
        no_template = GasTemplates(tuple(x for x in here if x != sp)) if len(here) > 1 else None
        # Three models on the sampled frames and the species' window, under the noise
        # model. Lowest BIC wins: template alone (the wings are the envelope) / template
        # and bands (both) / bands alone (there is no such gas here).
        bic_a, _ = bic_of(others, templates, cols=cols)
        bic_b, _ = bic_of(list(others) + hits, templates, cols=cols) if hits else (float("inf"), None)
        bic_c, _ = bic_of(list(others) + hits, no_template, cols=cols) if hits else (float("inf"), None)
        choice = min((("template-only", bic_a), ("template-and-bands", bic_b), ("bands-only", bic_c)), key=lambda t: t[1])[0]
        absorption_tests.append({"species": sp, "candidate_anchors_cm1": hits,
                                 "window_cm1": [round(lo_w, 1), round(hi_w, 1)],
                                 "anchors_in_window": len(others) + len(hits),
                                 "bic": {"template_only": bic_a, "template_and_bands": bic_b, "bands_only": bic_c},
                                 "decision": choice})
        if choice == "bands-only":
            continue
        entry = {"species": sp, "absorbed_anchors_cm1": (hits if choice == "template-only" else []),
                 "candidate_anchors_cm1": hits, "T_bounds": [250.0, 800.0], "width_bounds": list(GAS_WIDTH_BOUNDS)}
        gas_species.append(entry)
        if choice == "template-only":
            absorbed.update({h: sp for h in hits})
    if absorbed:
        anchors = np.array([a for a in anchors if float(a) not in absorbed])
    if wanted:
        ctx.log("gas: " + "; ".join(f"{t['species']}: {t['decision']} (candidates {t['candidate_anchors_cm1']})" for t in absorption_tests)
                + f"; {len(anchors)} surface bands remain")
    if anchors.size == 0 and not gas_species:
        raise ToolError("no anchor survived; nothing to emit")

    # --- band count by BIC (optional): fit sampled frames with the k most salient
    # anchors, k = 1..len(anchors), plus the gas templates; keep the k that minimises BIC.
    bic_table, bic_sweep = None, None
    if P["count"] == "bic" and sal_anchors_all.size > 1:
        # Candidates are EVERY saliency anchor, absorbed wings included, and the gas
        # templates ride along; BIC, not the prominence floor, decides the count.
        cand = sal_anchors_all
        order = np.argsort([-sal_lookup(a) for a in cand])
        gas_t = GasTemplates(tuple(g["species"] for g in gas_species)) if gas_species else None
        bic_table = []
        best_bic, rises = float("inf"), 0
        for kk in range(1, len(cand) + 1):
            sub = np.sort(cand[order[:kk]])
            b, cpn = bic_of(sub, gas_t)
            bic_table.append({"k": kk, "anchors_cm1": sub.round(1).tolist(), "bic": b, "chi2_per_n": cpn,
                              "frames_not_converged": solver_outcomes.get("not_converged", 0),
                              "frames_lsmr_after_svd_failure": solver_outcomes.get("lsmr_after_svd_failure", 0)})
            if b < best_bic:
                best_bic, rises = b, 0
            else:
                rises += 1
                if rises >= BIC_PATIENCE:
                    break
        bic_sweep = {"candidates": int(len(cand)), "last_k": int(bic_table[-1]["k"]),
                     "stopped_early": bool(bic_table[-1]["k"] < len(cand)), "patience": BIC_PATIENCE}
        best = min(bic_table, key=lambda r: r["bic"])
        anchors = np.sort(np.array([a for a in sal_anchors_all if any(abs(a - b) < 0.6 for b in best["anchors_cm1"])]))
        ctx.log("BIC over the band count: " + ", ".join(f"k={r['k']}: {r['bic']:.0f}" for r in bic_table)
                + f" -> k = {best['k']}"
                + (f" (stopped after {BIC_PATIENCE} consecutive rises; {len(cand)} candidates)"
                   if bic_sweep["stopped_early"] else ""))

    # The spacing each band's boxes are sized from: its distance to the nearest
    # neighbour, and for a LONE band the library's declared lone-band spacing --
    # the one the BIC comparison above already fitted a single band with. Sized
    # from the nearest distance alone, a lone anchor's boxes were [c, c] for the
    # centre and [floor, 0] for the width, and `count=bic` choosing one band on a
    # one-band spectrum wrote exactly that.
    d = band_spacing(anchors)
    dw = width_spacing(anchors)
    lone = len(anchors) == 1
    y_max = float(Xc.max())
    sal_at = np.array([sal_lookup(a) for a in anchors])
    tags = [f"{a:.0f}" for a in anchors]
    # A band's parameters and the band fit's table columns are named by this tag, so
    # two anchors within 1 cm-1 would mint a spec whose parameters collide. Only a
    # min_separation_cm1 below about 1 allows it; refused by name, nothing minted.
    clash = sorted({t for t in tags if tags.count(t) > 1})
    if clash:
        raise ToolError(f"anchors {[float(a) for a in anchors if f'{a:.0f}' in clash]} cm-1 share the "
                        f"name(s) {clash} (a band is named by its anchor to the nearest cm-1); raise "
                        f"min_separation_cm1 (now {P['min_separation_cm1']})")
    free = []
    for i, a in enumerate(anchors):
        free.append({"name": f"mu_{tags[i]}", "units": "cm-1",
                     "bounds": [float(a - P["centre_drift"] * d[i]), float(a + P["centre_drift"] * d[i])]})
    for i, a in enumerate(anchors):
        # No bounds: the band fit bounds each height by its FRAME's maximum, which a spec
        # cannot know, and the schema makes bounds optional. A number here would be read
        # as a cap by tcat-calibrate-ir -- and the maximum of THIS tool's baseline-
        # corrected frames is the wrong cap under another baseline.
        free.append({"name": f"h_{tags[i]}", "units": "1"})
    for i, a in enumerate(anchors):
        free.append({"name": f"w_{tags[i]}", "units": "cm-1",
                     "bounds": [float(P["fwhm_floor"]), float(P["fwhm_ceiling"] * dw[i])]})
    # A box with no room in it is a hypothesis no fit can use. The parameters can
    # still ask for one (centre_drift=0; a width floor at or above the ceiling), so
    # the refusal is here, by name, and nothing is minted.
    empty = [f"`{f['name']}` bounds {f['bounds']}" for f in free
             if "bounds" in f and not f["bounds"][0] < f["bounds"][1]]
    if empty:
        raise ToolError(
            "the boxes these parameters give have no room in them: " + "; ".join(empty)
            + f". They are sized from centre_drift={P['centre_drift']}, fwhm_floor={P['fwhm_floor']} "
            f"and fwhm_ceiling={P['fwhm_ceiling']} times each band's spacing "
            f"({[float(x) for x in d]} cm-1; capped at {LONE_BAND_SPACING_CM1:g} for the widths); "
            "a bounded fit needs lower < upper.")
    for g in gas_species:
        free.append({"name": f"a_gas_{g['species']}", "units": "1", "bounds": [0.0, y_max]})
    if gas_species:
        # One rotational temperature for every gas species: they share the cell, and a
        # buried envelope left with its own T runs to the ceiling and becomes a pedestal.
        free.append({"name": "T_gas", "units": "K", "bounds": gas_species[0]["T_bounds"]})
    if gas_species:
        # One instrument line width for every gas species: it is the spectrometer's.
        free.append({"name": "width_gas", "units": "cm-1", "bounds": gas_species[0]["width_bounds"]})

    derivation = (f"{P['method']}: gas {P['gas']}, count {P['count']}, segments {P['segments']}, explained_variance {P['explained_variance']}, lag {P['lag']}, "
                  f"|r|>{P['r_threshold']} (power {P['r_power']}), separation {P['min_separation_cm1']} cm-1, "
                  f"prominence {P['prominence_fraction']} x {P['prominence_reference']}, baseline {P['baseline']}"
                  + (f", frames {P['frames']}" if "frames" in P else "")
                  + (f", window {P['window_cm1']} cm-1" if "window_cm1" in P else ""))
    spec = {
        "schema_version": document.get("schema_version", "0.5.0"),
        "spec_id": f"ir-bands-{document['dataset_id']}",
        "family": "generated",
        "name": f"{len(anchors)} pseudo-Voigt bands" + (f" + {len(gas_species)} gas species" if gas_species else "") + f" discovered in {document['dataset_id']}",
        "description": ("Anchor wavenumbers where the time series of spectra carries time-correlated "
                        "variance, with per-band boxes from the nearest-neighbour spacing (a lone band's from "
                        "the declared lone-band spacing). Found without any "
                        "chemical input: a saliency responds to CHANGE, so a species at constant concentration "
                        "is absent from this list by construction, and a principal component is not a species."),
        "derivation": derivation,
        "parameter_transform": "none",
        "free_parameters": free,
        # The artifact's own id: the record the SDK commits beside this document IS
        # its provenance, stamped from the code that ran. An inline copy needs a
        # `created_at`, and a wall clock (or a machine name, which this used to
        # write as well) inside the document makes two runs of one computation
        # differ in bytes under an id that promises they do not.
        "provenance": ctx.artifact_id,
        "access_status": document.get("access_status", "internal"),
        "license": document.get("license", "proprietary"),
        "notes": ("Heights carry no bounds here: the band fit bounds each by its FRAME's maximum, which a spec "
                  "cannot know. Packing order [centres, heights, fwhms]."),
        "extensions": {
            "gas_species": gas_species,
            "gas_absorption_tests": absorption_tests,
            "gas_width": "shared",
            "segments": {"mode": P["segments"], "regimes": segments_out,
                         "found_in": {f"{a:.2f}": v for a, v in found_in.items() if any(abs(a - b) < 0.6 for b in anchors)}},
            # The envelope most isolated from the surface bands sets the run's temperature
            # (tcat-calibrate gas_temperature=resolved); it is one T for every species.
            **({"gas_temperature": {"mode": "resolved",
                                    "from": max((g["species"] for g in gas_species),
                                                key=lambda s: isolation(s, anchors))}} if gas_species else {}),
            "band_count": {"method": P["count"], **({"bic": bic_table, "sweep": bic_sweep} if bic_table else {})},
            "lineshape": {"profile": "pseudo_voigt", "eta": P["eta"],
                          "area_formula": "[eta*sqrt(pi)/(2 sqrt(ln 2)) + (1-eta)*pi/2] * height * fwhm"},
            "bounds_rule": {"centre_drift": P["centre_drift"], "fwhm_ceiling": P["fwhm_ceiling"],
                            "fwhm_floor": P["fwhm_floor"], "height": "frame maximum",
                            "spacing": "nearest neighbour; a lone band takes lone_band_spacing_cm1",
                            "lone_band_spacing_cm1": LONE_BAND_SPACING_CM1,
                            # A band far from every neighbour takes the lone band's
                            # width box: its fwhm ceiling is fwhm_ceiling x
                            # min(spacing, lone_band_spacing_cm1). Uncapped, an absent
                            # far band was fitted as a broad pedestal with spurious area.
                            "width_spacing": "min(spacing, lone_band_spacing_cm1)"},
            # `spacing_cm1` is what the boxes were sized from. A lone band has no
            # nearest neighbour, so that field is null for it and not a made-up distance.
            "bands": [{"anchor_cm1": float(a), "nearest_neighbour_cm1": (None if lone else float(d[i])),
                       "spacing_cm1": float(d[i]), "width_spacing_cm1": float(dw[i]),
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
    epilog=("The band count is decided by BIC by default (count=bic); count=prominence keeps\n"
            "every anchor the prominence floor admits. The floor is a fraction of the MEDIAN\n"
            "saliency (prominence_reference=median, default); `max` is kept by name but misses\n"
            "shoulders and weak bands. A band far from every neighbour takes the lone-band\n"
            "width box (bounds_rule.width_spacing in the emitted spec)."),
    run=_peaks,
    min_inputs=1,
    max_inputs=1,
    add_arguments=_arguments,
    hashed_parameters=_hashed,
    # Every --param key this implementation reads; any other is refused by name.
    known_parameters=frozenset({"method", *DEFAULTS, *ASLS_DEFAULTS, *OPTIONAL_WINDOWS}),
    artifact_name=_name,
    default_durability="durable",
    notes="tcat-peaks-ir. Input: a 2-D absorbance dataset from tcat-calibrate-ir. Output: a band model-spec.",
)

peaks_main = entry_point(PEAKS)
