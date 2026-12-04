# tcat-peaks-ir

A **tool spoke**: one CLI, `tcat-peaks-ir`, implementing the declared tool
`tcat-peaks` for transient infrared spectroscopy. Its identity is
`tcat-peaks@<version>+<digest8>`, the digest covering this package's source and the
library it declares, `tcat-spectra`.

```
tcat-peaks-ir --in <2-D absorbance dataset> [--param method=pca-saliency] \
    [--param explained_variance=0.999 lag=10 r_threshold=0.1 r_power=2 \
             min_separation_cm1=20 prominence_fraction=0.1 prominence_reference=median|max \
             baseline=rubberband count=bic|prominence \
             eta=0.5 centre_drift=0.25 fwhm_ceiling=2 fwhm_floor=1 frames=a:b window_cm1=lo:hi]
        -> a band model-spec: anchors with per-band boxes and the line shape, under a
           content-addressed id, with a one-line derivation; its provenance is the
           artifact's own id (the record beside it says which code ran)
```

**Band count and sparse spectra.** Since 0.2.0 the band count is decided by a model
comparison by default (`count=bic`): the k most salient anchors, k = 1..n, are fitted with
any gas templates to frames spread over the run, and the k that minimises the Bayesian
information criterion is kept. `count=prominence` (the source walkthrough's rule, the
default before 0.2.0) keeps every anchor the prominence floor admits. The floor is a fraction
of the *median* saliency by default (`prominence_reference=median`); with one or two bands
on an otherwise empty window the median is the noise level and every ripple clears it,
which is what the BIC count is for. `prominence_reference=max` makes the floor a fraction of
the *largest* saliency instead. It is kept by name but not recommended: measured on
synthetic data with a shoulder at about a fifth of the main band's height and a weak band
at under a tenth of it, `max` missed both.

**One band, and a band far from the rest.** A lone anchor has no neighbour to size its
boxes from, so it takes the library's declared lone-band spacing (50 cm-1: a centre box of
+/- 12.5 cm-1 and a width of 1 to 100 cm-1 with the default fractions), the same spacing the
BIC comparison fits a single band with. A band far from every neighbour takes the same
WIDTH box: its width ceiling is `fwhm_ceiling` times the smaller of its spacing and the
lone-band spacing. Sized from the full distance (hundreds of cm-1 for a band well below
the others), an absent band was fitted as a broad, low pedestal with spurious area. Its
centre box keeps the full spacing. The spec records both rules
(`extensions.bounds_rule`, and `spacing_cm1` / `width_spacing_cm1` per band). Boxes with no room in
them (`centre_drift=0`, a width floor at or above the ceiling) are refused by name. Heights carry no
bounds in the spec: the band fit bounds each by its frame's maximum, which a spec cannot
know. Two anchors within 1 cm-1 (they would share a name) are refused.

**Why a tool, and why a model-spec.** One spectrum cannot say how many bands it
holds -- any smooth curve is reproduced arbitrarily well by enough overlapping
profiles, in many different ways. A time series can, because real species evolve
smoothly and detector noise does not: principal components of the frame-by-
wavenumber matrix, weighted by their variance and by how smoothly their scores
evolve in time (a lag autocorrelation), give a *saliency* spectrum whose peaks are
where time-correlated structure lives. Those are the anchors. They are a hypothesis
about the sample, so they leave as a `model-spec` artifact and enter
`tcat-calibrate-ir` as `--in <spec>`, swappable against a literature list registered
through `tcat-spec`.

**What it does not do.** It never assigns chemistry (a principal component is not a
species), and it cannot see a species at constant concentration (a saliency
responds to CHANGE). Its output is discrete, so its sensitivity is measured by
re-running under a small grid of hyperparameters and comparing anchor lists --
seconds each -- not by differentiation.

## Install and check

```bash
pip install -e ".[dev]"     # scipy, jax and zarr>=3 are hard dependencies
tcat-conform tcat-peaks-ir --as tcat-peaks
pytest -q
```

## Provenance of the method

Gunnar L. Sly (Penn State), *Fitting Transient IR Spectra Without Assuming the Chemistry*,
2026. On the walkthrough's own measured run this reproduces his components, their
variance ratios and lag correlations, and his anchors to the printed precision, with
a centred SVD in place of scikit-learn's PCA.

## Contract

`__version__` is the contract version of this spoke's invocable surface; it moves
when a hashed parameter is added or an accepted value changes, never for a bug fix.
Re-run `tcat-spoke fingerprint` in any commit touching `src/`.
