"""Project helpers for the HGTD track-time starter notebooks (01 and 02).

Everything is in SuperNtuple units: GeV, mm and **ps**. See ``common.py`` for the generic helpers and
https://github.com/hfsf2026/datasets for the data documentation.

What the SuperNtuple offers for HGTD
------------------------------------
* ``Track_time``, ``Track_timeRes``, ``Track_hasValidTime``: the time of a track reconstructed from the HGTD hits
  associated with it (only possible for |eta| >~ 2.38). Invalid times are stored as -999; here they become NaN.
* ``RecoVtx_time``: computed only for PV0 (Athena ``VertexTimeAlg``), as the weighted mean time of a cluster of
  PV0-compatible HGTD tracks with pT > 1 GeV, i.e. from the same track times (features built from it are partly
  circular, see notebook 02).
* ``TruthVtx_time`` (truth hard-scatter vertex) and ``TruthPart_prodVtx_time``.
* There are **no HGTD hits** and no track extrapolations to the HGTD layers in these ntuples.

Naming rule used in the tables below: every column derived from truth contains ``truth`` in its name, so
``common.assert_no_truth`` catches it if it ever ends up among the model inputs.
"""
from __future__ import annotations

import awkward as ak
import numpy as np
import pandas as pd

import common as C

C_LIGHT = 0.299792458  # speed of light [mm/ps]
SIGMA_HIT = 35.0  # [ps] per-hit resolution that the reconstruction assigns to every HGTD hit (fixed constant in
#                    TrackTimeDefAndQualityAlg; checked with Track_timeRes in notebook 01). The *actual* resolution
#                    is somewhat worse: the pull of the track time is wider than one.
HGTD_ABS_ETA = (2.4, 4.0)  # nominal HGTD acceptance in |eta|

SAMPLE_LABELS = {
    "ttbar": r"$t\bar{t}$, $\langle\mu\rangle=200$",
    "vbf": r"VBF $H\to ZZ\to 4\nu$, $\langle\mu\rangle=200$",
}

# Fixed colours per category (the same category always gets the same colour, in all plots of this repository)
COLOR = {
    "hs": C.COLORS[0],         # hard-scatter (truth-matched) tracks / good times
    "pu": C.COLORS[1],         # tracks without a hard-scatter truth link: mostly pile-up, but -1 is not a PU label
    "displaced": C.COLORS[2],  # truth-matched tracks from a displaced production vertex
    "bad": C.COLORS[3],        # tracks with an unreliable ("bad") time
}

TRACK_VARS = ["pt", "eta", "phi", "time", "timeRes", "hasValidTime", "truthPart_idx", "truthProb", "z0", "d0",
              "theta", "quality", "nPixelHits", "nStripHits", "nPixelHoles", "nStripHoles", "chi2", "ndof",
              "recoVtx_idx"]
TRUTHPART_VARS = ["pt", "eta", "pdgId", "prodVtx_x", "prodVtx_y", "prodVtx_z", "prodVtx_time"]
TRUTHVTX_VARS = ["x", "y", "z", "time", "isHS"]
RECOVTX_VARS = ["z", "sumPt2", "time", "timeRes", "hasValidTime"]
BRANCHES = ([f"Track_{v}" for v in TRACK_VARS] + [f"TruthPart_{v}" for v in TRUTHPART_VARS]
            + [f"TruthVtx_{v}" for v in TRUTHVTX_VARS] + [f"RecoVtx_{v}" for v in RECOVTX_VARS] + ["eventNumber"])


# =============================================================================
# Loading
# =============================================================================
def load_events(sample: str = "ttbar", n_events: int | None = None) -> ak.Array:
    """Read the branches needed by the HGTD notebooks (one record per event)."""
    return C.load_superntuple(sample, BRANCHES, n_events=n_events)


def n_hgtd_hits(time_res, sigma_hit: float = SIGMA_HIT) -> np.ndarray:
    """Number of HGTD hits behind a track time, inverting timeRes = sigma_hit / sqrt(n) (the reconstruction assigns
    the same sigma_hit to every hit, so this is exact). 0 for invalid times."""
    tr = np.asarray(time_res, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.rint((sigma_hit / tr) ** 2)
    return np.where(np.isfinite(n) & (tr > 0), n, 0).astype(int)


# =============================================================================
# Flat tables
# =============================================================================
def _first(arr) -> np.ndarray:
    """First entry per event as float numpy array (NaN for empty lists)."""
    return ak.to_numpy(ak.fill_none(ak.firsts(arr), np.nan)).astype(float)


def event_table(ev: ak.Array) -> pd.DataFrame:
    """One row per event: PV0 (reco) and the truth hard-scatter vertex.

    ``pv0_*`` are reconstruction-level; ``truth_*`` columns are truth (labels / evaluation only).
    PV0 = RecoVtx[0] (highest sum pT^2), which is not always the true hard-scatter vertex.
    """
    pv0_has_time = _first(ev.RecoVtx_hasValidTime) == 1
    hs = ev.TruthVtx_isHS
    out = pd.DataFrame({
        "eventNumber": ak.to_numpy(ev.eventNumber),
        "pv0_z": _first(ev.RecoVtx_z),
        "pv0_has_time": pv0_has_time,
        "pv0_time": np.where(pv0_has_time, _first(ev.RecoVtx_time), np.nan),
        "pv0_timeRes": np.where(pv0_has_time, _first(ev.RecoVtx_timeRes), np.nan),
        "truth_hs_x": _first(ev.TruthVtx_x[hs]),
        "truth_hs_y": _first(ev.TruthVtx_y[hs]),
        "truth_hs_z": _first(ev.TruthVtx_z[hs]),
        "truth_hs_time": _first(ev.TruthVtx_time[hs]),
        "truth_pv0_is_hs": C.pv0_is_hs(ev),
    })
    out.index.name = "event"
    return out


def track_table(ev: ak.Array, mask=None) -> pd.DataFrame:
    """Flat table with one row per selected track (``mask``: jagged boolean like ``ev.Track_pt``).

    Columns
    -------
    event, itrk ......... event index (row of ``ev``) and track index inside the event
    reco ................ the Track_* variables without the prefix (time / timeRes are NaN when there is no valid
                          time), plus abs_eta, has_time, n_hits, chi2_ndof, z0sinth_pv0, dt_pv0, dt_pv0_signif,
                          eventNumber and the pv0_* columns of ``event_table`` (dt_pv0* use RecoVtx_time, which is
                          computed from the same HGTD track times)
    truth (labels only) . truth_idx, truth_prob (Track_truthPart_idx, Track_truthProb), truth_<TruthPart var>,
                          truth_prod_r, truth_prod_dz, truth_hs_*, truth_pv0_is_hs,
                          dt_truth (= time - truth HS vertex time), dt_truth_prod (= time - truth production time)
    """
    if mask is None:
        mask = ak.ones_like(ev.Track_pt, dtype=bool)
    counts = ak.to_numpy(ak.sum(mask, axis=1))
    event = np.repeat(np.arange(len(ev)), counts)
    df = pd.DataFrame({"event": event,
                       "itrk": ak.to_numpy(ak.flatten(ak.local_index(ev.Track_pt)[mask]))})
    for v in TRACK_VARS:
        df[v] = ak.to_numpy(ak.flatten(ev[f"Track_{v}"][mask]))
    df = df.rename(columns={"truthPart_idx": "truth_idx", "truthProb": "truth_prob"})

    # --- reco-level derived quantities
    df["has_time"] = df["hasValidTime"] == 1
    df["time"] = df["time"].where(df["has_time"]).astype(float)
    df["timeRes"] = df["timeRes"].where(df["has_time"]).astype(float)
    df["n_hits"] = n_hgtd_hits(df["timeRes"])
    df["abs_eta"] = np.abs(df["eta"])
    df["chi2_ndof"] = (df["chi2"] / df["ndof"]).where(df["ndof"] > 0)

    evt = event_table(ev)
    for c in evt.columns:
        df[c] = evt[c].to_numpy()[event]
    df["z0sinth_pv0"] = (df["z0"] - df["pv0_z"]) * np.sin(df["theta"])
    df["dt_pv0"] = np.abs(df["time"] - df["pv0_time"])  # NaN if the track or PV0 has no valid time
    df["dt_pv0_signif"] = df["dt_pv0"] / np.hypot(df["timeRes"], df["pv0_timeRes"])

    # --- truth particle linked to the track (NaN when there is none). Truth: never a model input.
    idx = ev.Track_truthPart_idx[mask]
    safe = ak.mask(idx, idx >= 0)
    for v in TRUTHPART_VARS:
        df[f"truth_{v}"] = ak.to_numpy(ak.flatten(ak.fill_none(ev[f"TruthPart_{v}"][safe], np.nan))).astype(float)
    df["truth_prod_r"] = np.hypot(df["truth_prodVtx_x"], df["truth_prodVtx_y"])
    df["truth_prod_dz"] = df["truth_prodVtx_z"] - df["truth_hs_z"]
    df["dt_truth"] = df["time"] - df["truth_hs_time"]
    df["dt_truth_prod"] = df["time"] - df["truth_prodVtx_time"]
    return df


# =============================================================================
# Selections and labels
# =============================================================================
def is_hs_matched(df: pd.DataFrame, min_prob: float = 0.5) -> pd.Series:
    """Track linked to a hard-scatter truth particle with match probability > ``min_prob``."""
    return (df["truth_idx"] >= 0) & (df["truth_prob"] > min_prob)


def is_prompt(df: pd.DataFrame, max_r: float = 1.0, max_dz: float = 1.0) -> pd.Series:
    """Truth production vertex within ``max_r`` [mm] of the beam line and ``max_dz`` [mm] in z of the truth HS vertex."""
    return (df["truth_prod_r"] < max_r) & (np.abs(df["truth_prod_dz"]) < max_dz)


def prompt_hs_mask(df: pd.DataFrame, min_prob: float = 0.5, max_r: float = 1.0, max_dz: float = 1.0) -> pd.Series:
    """The labelled track sample of both notebooks: truth-matched, prompt, hard-scatter tracks with a valid time."""
    return df["has_time"] & is_hs_matched(df, min_prob) & is_prompt(df, max_r, max_dz)


def bad_time_label(df: pd.DataFrame, n_sigma: float = 3.0) -> pd.Series:
    """Truth label: the track time is 'bad' if |t_track - t_HS(truth)| > n_sigma * Track_timeRes."""
    return np.abs(df["dt_truth"]) > n_sigma * df["timeRes"]


# =============================================================================
# Local track density around a track (reco only)
# =============================================================================
def neighbour_features(ev: ak.Array, df: pd.DataFrame, radii=(0.05, 0.1), chunk_size: int = 500) -> pd.DataFrame:
    """Neighbours of each track in ``df`` among the *other* tracks of the event that have a valid HGTD time.

    Returns a DataFrame aligned with ``df`` with
      ``n_nb_dr<r>`` number of other valid-time tracks within Delta R < r (one column per radius),
      ``dr_nn``     Delta R to the nearest valid-time track,
      ``dt_nn``     |t_track - t_nearest| [ps] for that nearest track (meaningful only for tracks with a valid time).
    ``df`` must come from ``track_table`` (rows ordered by event, then track index). Distances use the perigee
    eta/phi, i.e. they ignore the bending in the solenoid field between the beam line and the HGTD.
    """
    event, itrk = df["event"].to_numpy(), df["itrk"].to_numpy()
    if np.any(np.diff(event) < 0):
        raise ValueError("df must be ordered by event (as returned by track_table)")
    targets = ak.unflatten(itrk, np.bincount(event, minlength=len(ev)))
    cols = {f"n_nb_dr{r:g}": [] for r in radii}
    cols.update(dr_nn=[], dt_nn=[])
    for start in range(0, len(ev), chunk_size):
        e, ti = ev[start:start + chunk_size], targets[start:start + chunk_size]
        valid = e.Track_hasValidTime == 1
        tgt = ak.zip({"eta": e.Track_eta[ti], "phi": e.Track_phi[ti], "t": e.Track_time[ti], "i": ti})
        nb = ak.zip({"eta": e.Track_eta[valid], "phi": e.Track_phi[valid], "t": e.Track_time[valid],
                     "i": ak.local_index(e.Track_eta)[valid]})
        a, b = ak.unzip(ak.cartesian([tgt, nb], nested=True))
        dr = C.delta_r(a.eta, a.phi, b.eta, b.phi)
        dr = ak.where(a.i == b.i, np.inf, dr)  # exclude the track itself
        for r in radii:
            cols[f"n_nb_dr{r:g}"].append(ak.to_numpy(ak.flatten(ak.sum(dr < r, axis=-1))))
        j = ak.argmin(dr, axis=-1, keepdims=True)
        dr_nn = ak.fill_none(ak.flatten(dr[j], axis=-1), np.inf)
        dt_nn = ak.fill_none(ak.flatten(np.abs(a.t - b.t)[j], axis=-1), np.nan)
        cols["dr_nn"].append(ak.to_numpy(ak.flatten(dr_nn)))
        cols["dt_nn"].append(ak.to_numpy(ak.flatten(dt_nn)))
    out = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()}, index=df.index)
    out["dr_nn"] = out["dr_nn"].replace(np.inf, np.nan)  # no other valid-time track in the event
    return out


# =============================================================================
# Statistics helpers for plots
# =============================================================================
def fraction_in_bins(x, passed, bins, min_count: int = 10) -> dict:
    """Fraction of entries with ``passed`` in bins of ``x`` with binomial errors (NaN below ``min_count``)."""
    x, passed = np.asarray(x, dtype=float), np.asarray(passed, dtype=bool)
    bins = np.asarray(bins, dtype=float)
    n_all, _ = np.histogram(x, bins)
    n_pass, _ = np.histogram(x[passed], bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(n_all >= min_count, n_pass / n_all, np.nan)
        err = np.sqrt(frac * (1 - frac) / n_all)
    return {"center": 0.5 * (bins[1:] + bins[:-1]), "halfwidth": 0.5 * np.diff(bins),
            "frac": frac, "err": err, "n": n_all}


def plot_fraction(ax, res: dict, **kwargs):
    """Draw the output of ``fraction_in_bins`` as points with error bars (x error = bin half-width)."""
    kwargs.setdefault("fmt", "o")
    kwargs.setdefault("ms", 4)
    return ax.errorbar(res["center"], res["frac"], xerr=res["halfwidth"], yerr=res["err"], **kwargs)


def gauss(x, amp, mu, sigma):
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def fit_gaussian_core(x, n_sigma: float = 2.0, n_bins: int = 40, n_iter: int = 4) -> dict:
    """Iterative binned Gaussian fit of the *core* of a distribution (fit range mean +- n_sigma * sigma).

    Starts from the median and the 16-84% half-width and fits ``n_iter`` times, each time in the range given by the
    previous estimate.
    Returns mu, sigma (+ errors) and ``n_core`` = number of entries described by the Gaussian, so that the curve
    for a histogram with bin width w is ``n_core * w * Normal(x; mu, sigma)``.
    """
    from scipy.optimize import curve_fit

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    q16, mu, q84 = np.percentile(x, [16, 50, 84])
    sigma = 0.5 * (q84 - q16)
    pcov = np.full((3, 3), np.nan)
    width = np.nan
    for _ in range(n_iter):
        h, edges = np.histogram(x, bins=n_bins, range=(mu - n_sigma * sigma, mu + n_sigma * sigma))
        centers, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
        popt, pcov = curve_fit(gauss, centers, h, p0=[h.max(), mu, sigma], sigma=np.sqrt(np.maximum(h, 1)),
                               absolute_sigma=True)
        amp, mu, sigma = popt[0], popt[1], abs(popt[2])
    err = np.sqrt(np.diag(pcov))
    return {"mu": mu, "sigma": sigma, "mu_err": err[1], "sigma_err": err[2],
            "n_core": amp * sigma * np.sqrt(2 * np.pi) / width}


def gauss_curve(fit: dict, x, bin_width: float):
    """Expected counts per bin of width ``bin_width`` for the Gaussian of ``fit_gaussian_core``."""
    return fit["n_core"] * bin_width * np.exp(-0.5 * ((x - fit["mu"]) / fit["sigma"]) ** 2) / (
        np.sqrt(2 * np.pi) * fit["sigma"])
