# tcat-peaks-ir

A **tool spoke**: one CLI, `tcat-peaks-ir`, implementing the declared tool
`tcat-peaks` for transient infrared spectroscopy. Its identity is
`tcat-peaks@<version>+<digest8>`, the digest covering this package's source and the
library it declares, `tcat-spectra`.

```
tcat-peaks-ir --in <2-D absorbance dataset> [--param method=pca-saliency] \
    [--param explained_variance=0.999 lag=10 r_threshold=0.1 r_power=2 \
             min_separation_cm1=20 prominence_fraction=0.1 baseline=rubberband \
             eta=0.5 centre_drift=0.25 fwhm_ceiling=2 fwhm_floor=1 frames=a:b window_cm1=lo:hi]
        -> a band model-spec: anchors with per-band boxes and the line shape, under a
           content-addressed id, with a full provenance record and a one-line derivation
```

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
pip install -e ".[fit,dev]"
tcat-conform tcat-peaks-ir --as tcat-peaks
pytest -q -m "not slow and not needs_data"
```

## Provenance of the method

Gunnar L. Sly (PSU), *Fitting Transient IR Spectra Without Assuming the Chemistry*,
2026. On the 2054 CO/O2 dosing export this reproduces his five components, their
variance ratios and lag-10 correlations, and his seven anchors (1848.8, 2019.8,
2089.2, 2115.0, 2178.0, 2332.2, 2363.1 cm-1) to the printed precision, with a
centred SVD in place of scikit-learn's PCA.

## Contract

`__version__` is the contract version of this spoke's invocable surface; it moves
when a hashed parameter is added or an accepted value changes, never for a bug fix.
Re-run `tcat-spoke fingerprint` in any commit touching `src/`.
