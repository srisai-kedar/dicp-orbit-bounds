import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algorithms.conformal import aci_online, conformal_quantile  # noqa: E402
from src.algorithms.dicp import DICP, DragNormalizer  # noqa: E402
from src.data.build_dataset import silver_pairs  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from src.data.tle import load_tles, propagate_single, rsw_components, split_jd  # noqa: E402
from evaluation.metrics import holm, sign_flip_test  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/default.yaml"))
ISS = ("1 25544U 98067A   24131.51782528  .00094118  00000+0  16239-2 0  9993",
       "2 25544  51.6390 172.5627 0003168 173.8806 268.3532 15.51146362452413")


def test_tle_roundtrip(tmp_path):
    f = tmp_path / "iss.txt"
    f.write_text("\n".join(ISS))
    df = load_tles(f)
    assert len(df) == 1 and df.norad[0] == 25544
    assert 350 < df.alt_km[0] < 450
    from src.data.tle import satrecs
    s = satrecs(df)[0]
    jd, fr = split_jd(np.array([df.epoch[0] + 1.0]))
    r, v, e = propagate_single(s, jd, fr)
    err = rsw_components(r - r, r, v)
    assert np.allclose(err, 0)
    # along-track unit check: a displacement along v projects onto S
    dr = v / np.linalg.norm(v) * 100.0
    c = rsw_components(dr, r, v)
    assert abs(c[0, 1] - 100.0) < 1.0


def test_gcrs_teme_small_rotation():
    t = np.array([2460441.0])
    p = np.array([[7.0e6, 0, 0]])
    q = gcrs_to_teme(t, p)
    assert abs(np.linalg.norm(q) - 7.0e6) < 1e-3
    assert 1e3 < np.linalg.norm(q - p) < 5e5        # precession/nutation since J2000: ~tens of km at 7000 km


def test_groops_reader(tmp_path):
    d = tmp_path / "sat"; d.mkdir()
    with gzip.open(d / "a_60s.csv.gz", "wt") as g:
        g.write("mjd_gps,x_m,y_m,z_m\n60440.0,1,2,3\n60440.000694444444,4,5,6\n")
    T, P = read_orbit_dir(d)
    assert len(T) == 2 and P.shape == (2, 3)
    assert abs(T[0] - (60440.0 + 2400000.5 - 18 / 86400)) < 1e-9


def test_conformal_coverage_exchangeable():
    rng = np.random.default_rng(1)
    cov = []
    for _ in range(300):
        s = rng.exponential(size=501)
        q = conformal_quantile(s[:500], 0.1)
        cov.append(s[500] <= q)
    assert 0.86 < np.mean(cov) < 0.95


def test_aci_causal_runs():
    rng = np.random.default_rng(2)
    n = 3000
    s = rng.exponential(size=n) * np.r_[np.ones(n // 2), 3 * np.ones(n // 2)]   # shift half-way
    tp = np.arange(n, dtype=float); tl = tp + 5
    q = aci_online(s, np.zeros(n, int), tp, tl, rng.exponential(size=1000), np.zeros(1000, int), 0.1, 0.01, 500)
    late = (s[-1000:] <= q[-1000:]).mean()
    assert late > 0.8          # adapts after the shift


def test_holm_and_signflip():
    p = sign_flip_test(np.r_[np.ones(20)], n_draws=20000)
    assert p < 1e-3
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] == 0.03 and abs(adj["b"] - 0.08) < 1e-12


def test_silver_pairs_on_constructed_history():
    # build a fake TLE history of one object by re-epoching the ISS TLE is not possible without a fitter;
    # instead use identical TLE copies at shifted epochs -> pipeline must run and give finite errors.
    from sgp4.api import Satrec, WGS72
    s = Satrec.twoline2rv(*ISS, WGS72)
    rows = []
    for k in range(10):
        rows.append(dict(norad=25544, jd=s.jdsatepoch + 0.5 * k, fr=s.jdsatepochF, epoch=s.jdsatepoch + s.jdsatepochF + 0.5 * k,
                         line1=ISS[0], line2=ISS[1], n=s.no_kozai / 60, a=6.79e6 - 30 * k, alt_km=415, perigee_km=410,
                         ecc=s.ecco, inc=s.inclo, bstar=s.bstar, ndot_tle=s.ndot, object_type="PAYLOAD"))
    df = pd.DataFrame(rows)
    out = silver_pairs(df, None, CFG, np.random.default_rng(0))
    assert len(out) > 0 and np.isfinite(out[["e_R", "e_S", "e_W"]].to_numpy()).all()


def test_normalizer_tau_squared():
    d = pd.DataFrame(dict(tau=[1.0, 2.0], n=[1.1e-3, 1.1e-3], adot_hat=[-1e-3, -1e-3], kp_now=[3.0, 3.0]))
    nm = DragNormalizer(0.15, 0.3)
    nm.s = {"R": (0.0, 0.0), "S": (0.0, 0.0), "W": (0.0, 0.0)}
    nm.floor = 0.0
    z = nm.z(d)
    assert abs(z[1, 1] / z[0, 1] - 4.0) < 1e-9
    assert abs(z[1, 0] / z[0, 0] - 2.0) < 1e-9
