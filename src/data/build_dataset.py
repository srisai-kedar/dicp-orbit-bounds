"""Build prediction-error samples from TLE histories.

Silver truth: error of SGP4(TLE_k) at the epoch of a later TLE_j of the same object, against SGP4(TLE_j)
at its own epoch. Gold truth: error against precise orbits (SP3), e.g. Swarm A/B/C.

Every feature is computed from information available at the prediction epoch t_k (no look-ahead).
`kp_win` (max Kp over the prediction window) is an EVALUATION label only and is never a model input.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .spaceweather import SpaceWeather
from .tle import (DAY, decay_rate_history, load_tles, propagate_matrix, propagate_single,
                  rsw_components, satrecs, split_jd)

HORIZON_STRATA = [0.05, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0]


def maneuver_steps(ep, a, adot, sigma_mult):
    """Boolean per consecutive step (len-1) flagging likely manoeuvres or TLE outliers."""
    if len(ep) < 3:
        return np.zeros(max(len(ep) - 1, 0), bool)
    dt = np.diff(ep) * DAY
    resid = np.diff(a) - adot[:-1] * dt
    med = np.median(resid)
    mad = 1.4826 * np.median(np.abs(resid - med)) + 1e-9
    return np.abs(resid - med) > max(sigma_mult * mad, 200.0)


def common_features(obj: pd.DataFrame, k_idx, sw: SpaceWeather | None, cfg):
    f = {
        "alt_km": obj.alt_km.to_numpy()[k_idx],
        "n": obj.n.to_numpy()[k_idx],
        "ecc": obj.ecc.to_numpy()[k_idx],
        "inc": obj.inc.to_numpy()[k_idx],
        "bstar": obj.bstar.to_numpy()[k_idx],
        "adot_hat": obj.adot_hat.to_numpy()[k_idx],
        "tle_gap_prev": obj.gap_prev.to_numpy()[k_idx],
    }
    t_k = obj.epoch.to_numpy()[k_idx]
    if sw is not None:
        f["kp_now"] = sw.kp_max(t_k - cfg["data"]["kp_lookback_hours"] / 24.0, t_k)
        f["f107_now"] = sw.f107_at(t_k)
    else:
        f["kp_now"] = np.full(len(k_idx), np.nan)
        f["f107_now"] = np.full(len(k_idx), np.nan)
    return f


def prepare_object(obj: pd.DataFrame, cfg) -> pd.DataFrame:
    obj = obj.sort_values("epoch").reset_index(drop=True)
    ep = obj.epoch.to_numpy()
    obj["adot_hat"] = decay_rate_history(ep, obj.a.to_numpy(), obj.ndot_tle.to_numpy(), obj.n.to_numpy(),
                                         cfg["data"]["decay_window_days"], cfg["data"]["decay_min_tles"])
    obj["gap_prev"] = np.r_[np.nan, np.diff(ep)]
    return obj


def silver_pairs(obj: pd.DataFrame, sw, cfg, rng) -> pd.DataFrame:
    obj = prepare_object(obj, cfg)
    ep = obj.epoch.to_numpy()
    m = len(obj)
    if m < 5:
        return pd.DataFrame()
    sig = float(os.environ.get("MANEUVER_SIGMA", cfg["data"]["maneuver_dn_sigma"]))   # post hoc sensitivity: very large = keep maneuvers
    steps = maneuver_steps(ep, obj.a.to_numpy(), obj.adot_hat.to_numpy(), sig)
    cum_flag = np.r_[0, np.cumsum(steps)]           # number of flagged steps before index i
    sats = satrecs(obj)
    # reference states of every TLE at its own epoch
    r_ref = np.empty((m, 3)); v_ref = np.empty((m, 3))
    for i, s in enumerate(sats):
        r, v, e = propagate_single(s, [obj.jd[i]], [obj.fr[i]])
        r_ref[i], v_ref[i] = r[0], v[0]
    maxh = cfg["max_horizon_days"]; minh = cfg["min_horizon_days"]
    per = cfg["data"]["silver_max_pairs_per_tle"]
    K, J = [], []
    for k in range(m - 1):
        js = np.arange(k + 1, np.searchsorted(ep, ep[k] + maxh, side="right"))
        if len(js) == 0:
            continue
        tau = ep[js] - ep[k]
        js = js[(tau >= minh) & (cum_flag[js] == cum_flag[k])]
        if len(js) == 0:
            continue
        tau = ep[js] - ep[k]
        strata = np.digitize(tau, HORIZON_STRATA)
        chosen = []
        for s_ in np.unique(strata):
            cand = js[strata == s_]
            chosen.extend(rng.choice(cand, size=min(2, len(cand)), replace=False))
        chosen = np.array(chosen)
        if len(chosen) > per:
            chosen = rng.choice(chosen, per, replace=False)
        K.extend([k] * len(chosen)); J.extend(chosen)
    if not K:
        return pd.DataFrame()
    K = np.array(K); J = np.array(J)
    # propagate TLE_k to epoch_j in blocks of k
    err = np.empty((len(K), 3)); ok = np.ones(len(K), bool)
    for k in np.unique(K):
        sel = np.where(K == k)[0]
        r, v, e = propagate_single(sats[k], obj.jd.to_numpy()[J[sel]], obj.fr.to_numpy()[J[sel]])
        ok[sel] = e == 0
        err[sel] = rsw_components(r - r_ref[J[sel]], r_ref[J[sel]], v_ref[J[sel]])
    f = common_features(obj, K, sw, cfg)
    tau = ep[J] - ep[K]
    out = pd.DataFrame(dict(norad=obj.norad.iloc[0], t_k=ep[K], tau=tau,
                            e_R=err[:, 0], e_S=err[:, 1], e_W=err[:, 2], truth="silver", **f))
    if sw is not None:
        out["kp_win"] = sw.kp_max(ep[K], ep[K] + tau)
    out["object_type"] = obj.object_type.iloc[0] if "object_type" in obj else None
    return out[ok].reset_index(drop=True)


def gold_pairs(obj: pd.DataFrame, T_sp3, P_truth, sw, cfg, taus=None, to_teme=None) -> pd.DataFrame:
    """Prediction errors against precise orbits (T in JD UTC, P in m).

    If `to_teme` is given, P is in an inertial frame (e.g. GCRS); positions are interpolated there and
    only the needed truth points are converted to TEME (in one batch).
    """
    from .sp3 import interp_positions
    obj = prepare_object(obj, cfg)
    ep = obj.epoch.to_numpy()
    if taus is None:
        taus = np.geomspace(cfg["min_horizon_days"], cfg["max_horizon_days"], 16)
    sig = float(os.environ.get("MANEUVER_SIGMA", cfg["data"]["maneuver_dn_sigma"]))   # post hoc sensitivity: very large = keep maneuvers
    steps = maneuver_steps(ep, obj.a.to_numpy(), obj.adot_hat.to_numpy(), sig)
    cum_flag = np.r_[0, np.cumsum(steps)]
    K, Tt = [], []
    for k in range(len(ep)):
        t = ep[k] + taus
        jlast = np.searchsorted(ep, t, side="right") - 1
        valid = (cum_flag[np.clip(jlast, 0, len(ep) - 1)] == cum_flag[k]) & (t <= T_sp3[-1]) & (t >= T_sp3[0])
        K.append(np.full(valid.sum(), k)); Tt.append(t[valid])
    K = np.concatenate(K); Tt = np.concatenate(Tt)
    if len(K) == 0:
        return pd.DataFrame()
    truth = interp_positions(T_sp3, P_truth, Tt)
    good = np.isfinite(truth[:, 0])
    K, Tt, truth = K[good], Tt[good], truth[good]
    if to_teme is not None:
        truth = to_teme(Tt, truth)
    sats = satrecs(obj)
    err = np.empty((len(K), 3)); code = np.zeros(len(K), int)
    for k in np.unique(K):
        sel = np.where(K == k)[0]
        jd, fr = split_jd(Tt[sel])
        r, v, e = propagate_single(sats[k], jd, fr)
        err[sel] = rsw_components(r - truth[sel], r, v)
        code[sel] = e
    out = pd.DataFrame(dict(t_k=ep[K], tau=Tt - ep[K], e_R=err[:, 0], e_S=err[:, 1], e_W=err[:, 2]))
    f = common_features(obj, K, sw, cfg)
    for c, val in f.items():
        out[c] = val
    out["norad"] = obj.norad.iloc[0]
    out["truth"] = "gold"
    if sw is not None:
        out["kp_win"] = sw.kp_max(out.t_k.to_numpy(), out.t_k.to_numpy() + out.tau.to_numpy())
    return out[code == 0].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tle", nargs="+", required=True)
    ap.add_argument("--sw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    tles = load_tles(args.tle)
    sw = SpaceWeather.from_celestrak_csv(args.sw)
    rng = np.random.default_rng(args.seed)
    parts = [silver_pairs(g, sw, cfg, rng) for _, g in tles.groupby("norad")]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out) if args.out.endswith(".parquet") else df.to_csv(args.out, index=False)
    print(f"{len(df)} samples from {df.norad.nunique()} objects -> {args.out}")


if __name__ == "__main__":
    main()
