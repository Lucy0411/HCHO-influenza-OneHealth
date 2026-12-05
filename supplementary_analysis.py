import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from patsy import dmatrix
from scipy import stats

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "state_week.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

CLINICAL = [("y_nssp", "Emergency department visits"),
            ("y_pos", "Laboratory test positivity"),
            ("y_ili", "Influenza-like illness")]
VCOV = {"CRV1": "state_fips"}


def spline(x, name, df=4):
    b = pd.DataFrame(index=x.index, columns=[f"{name}_s{i}" for i in range(df)], dtype=float)
    ok = x.notna()
    b.loc[ok] = np.asarray(dmatrix(f"cr(x, df={df}) - 1", {"x": x[ok]}))
    return b


MET = " + ".join([f"{n}_s{i}" for n in ("t0", "t3", "q0", "q3") for i in range(4)] + ["prcp"])


def load():
    p = pd.read_csv(DATA, dtype={"state_fips": str}, parse_dates=["week_end"])
    p["hcho3"] = p[["hcho", "hcho_l1", "hcho_l2"]].mean(axis=1, skipna=False)
    p["tavg3"] = p[["tavg", "tavg_l1", "tavg_l2"]].mean(axis=1, skipna=False)
    p["spfh3"] = p[["spfh", "spfh_l1", "spfh_l2"]].mean(axis=1, skipna=False)
    p = p.dropna(subset=["hcho3", "tavg", "tavg3", "spfh", "spfh3", "prcp"]).reset_index(drop=True)
    iqr = p.hcho3.quantile(0.75) - p.hcho3.quantile(0.25)
    p["hcho_iqr"] = p.hcho3 / iqr
    p = pd.concat([p, spline(p.tavg, "t0"), spline(p.tavg3, "t3"), spline(p.spfh, "q0"), spline(p.spfh3, "q3")], axis=1)
    p["wk"] = p.week_end.dt.strftime("%Y-%m-%d")
    p["st_cm"] = p.state_fips + "_" + p.week_end.dt.month.astype(str)
    return p, iqr


def pct(b, base="e"):
    return 100 * (np.exp(b) - 1) if base == "e" else 100 * (10 ** b - 1)


def regional(p):
    rows, het = [], []
    for y, lab in CLINICAL:
        d = p.dropna(subset=[y]).copy()
        d["tid"] = ((d.week_end - d.week_end.min()).dt.days // 7).astype(int)
        d["pid"] = pd.factorize(d.state_fips)[0]
        dk = dict(vcov="DK", vcov_kwargs={"lag": 4, "time_id": "tid", "panel_id": "pid"})
        regions = sorted(d.hhs.unique())
        for r in regions:
            d[f"h_r{r}"] = d.hcho_iqr * (d.hhs == r)
        terms = [f"h_r{r}" for r in regions]
        f = pf.feols(f"{y} ~ {' + '.join(terms)} + {MET} | st_cm + wk", data=d, **dk)
        t = f.tidy()
        t0 = pf.feols(f"{y} ~ hcho_iqr + {MET} | st_cm + wk", data=d, **dk).tidy().loc["hcho_iqr"]
        rows.append(dict(outcome=lab, hhs_region="All", states=d.state_fips.nunique(), n=len(d), pct=pct(t0.Estimate),
                         lo=pct(t0["2.5%"]), hi=pct(t0["97.5%"]), p=t0["Pr(>|t|)"]))
        for r in regions:
            v = f"h_r{r}"
            rows.append(dict(outcome=lab, hhs_region=int(r), states=d.loc[d.hhs == r, "state_fips"].nunique(),
                             n=int((d.hhs == r).sum()), pct=pct(t.loc[v, "Estimate"]), lo=pct(t.loc[v, "2.5%"]),
                             hi=pct(t.loc[v, "97.5%"]), p=t.loc[v, "Pr(>|t|)"]))
        names = list(f.coef().index)
        R = np.zeros((len(terms) - 1, len(names)))
        for i in range(1, len(terms)):
            R[i - 1, names.index(terms[0])], R[i - 1, names.index(terms[i])] = -1, 1
        rb = R @ f.coef().values
        W = float(rb @ np.linalg.solve(R @ f._vcov @ R.T, rb))
        q, T = R.shape[0], d.tid.nunique()
        het.append(dict(outcome=lab, F=W / q, df1=q, df2=T - 1, p=float(stats.f.sf(W / q, q, T - 1))))
    a, b = pd.DataFrame(rows), pd.DataFrame(het)
    a.to_csv(RESULTS / "regional_estimates.csv", index=False)
    b.to_csv(RESULTS / "regional_heterogeneity.csv", index=False)
    return a, b


def fire_terms(p):
    rows = []
    for y, lab in CLINICAL:
        d = p.dropna(subset=[y, "fire3"])
        f = pf.feols(f"{y} ~ hcho_iqr + fire3 + {MET} | st_cm + wk", data=d, vcov=VCOV)
        t = f.tidy()
        for v, name in [("hcho_iqr", "HCHO, fire adjusted"), ("fire3", "Vegetation fire, HCHO adjusted")]:
            rows.append(dict(outcome=lab, term=name, pct=pct(t.loc[v, "Estimate"]), lo=pct(t.loc[v, "2.5%"]),
                             hi=pct(t.loc[v, "97.5%"]), p=t.loc[v, "Pr(>|t|)"], n=f._N))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "vegetation_fire.csv", index=False)
    return out


if __name__ == "__main__":
    p, iqr = load()
    pd.set_option("display.width", 200)
    a, b = regional(p)
    print(a.round(3).to_string(index=False))
    print(b.round(4).to_string(index=False))
    print(fire_terms(p).round(3).to_string(index=False))
