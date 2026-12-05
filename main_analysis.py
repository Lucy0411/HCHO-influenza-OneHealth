import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from patsy import build_design_matrices, dmatrix

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "state_week.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

BINS = [-9, -0.3, -0.1, 0.1, 0.3, 9]
BIN_LABELS = ["< -0.3", "-0.3 to -0.1", "-0.1 to 0.1", "0.1 to 0.3", "> 0.3"]
ANIMAL_TERMS = [f"{a}_{k}" for a in ("any", "log") for k in ("dairy", "poultry", "wild")]
CLINICAL = [("y_nssp", "Emergency department visits"),
            ("y_pos", "Laboratory test positivity"),
            ("y_ili", "Influenza-like illness")]
FE = "st_cm + wk"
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
    p["hcho_iqr"], p["hcho_lead_iqr"] = p.hcho3 / iqr, p.hcho_f2 / iqr
    p = pd.concat([p, spline(p.tavg, "t0"), spline(p.tavg3, "t3"), spline(p.spfh, "q0"), spline(p.spfh3, "q3")], axis=1)
    month = p.week_end.dt.month
    p["wk"] = p.week_end.dt.strftime("%Y-%m-%d")
    p["st_cm"] = p.state_fips + "_" + month.astype(str)
    p["hhs_wk"] = p.hhs.astype(str) + "_" + p.wk
    p["season"] = month.isin([10, 11, 12, 1, 2, 3])
    p["anom"] = p.hcho3 - p.groupby("st_cm").hcho3.transform("mean")
    p["abin"] = pd.cut(p.anom, BINS, labels=False)
    for k in (0, 1, 3, 4):
        p[f"ab{k}"] = (p.abin == k).astype(float)
    for v in ("flu", "covid", "rsv"):
        p[f"l_{v}"] = np.log(p[f"pp_{v}"] + 0.1)
    return p, iqr


def pct(b, base="e"):
    return 100 * (np.exp(b) - 1) if base == "e" else 100 * (10 ** b - 1)


def fit(d, y, rhs, fe=FE):
    return pf.feols(f"{y} ~ {rhs} | {fe}", data=d.dropna(subset=[y]), vcov=VCOV)


def row(f, term, base="e", **info):
    t = f.tidy().loc[term]
    return dict(**info, term=term, coef=t.Estimate, pct=pct(t.Estimate, base), lo=pct(t["2.5%"], base),
                hi=pct(t["97.5%"], base), p=t["Pr(>|t|)"], n=f._N)


def main_estimates(p, iqr):
    rows = []
    base = f"hcho_iqr + {MET}"
    for y, lab in CLINICAL:
        d = p.dropna(subset=[y])
        rows.append(row(fit(d, y, base), "hcho_iqr", outcome=lab, model="Main estimate"))
        rows.append(row(fit(d[d.season], y, base), "hcho_iqr", outcome=lab, model="Influenza season (Oct-Mar)"))
        rows.append(row(fit(d[~d.season], y, base), "hcho_iqr", outcome=lab, model="Off-season (Apr-Sep)"))
        f = fit(d.dropna(subset=["hcho_lead_iqr"]), y, f"hcho_iqr + hcho_lead_iqr + {MET}")
        rows.append(row(f, "hcho_iqr", outcome=lab, model="Negative control: current HCHO"))
        rows.append(row(f, "hcho_lead_iqr", outcome=lab, model="Negative control: HCHO 2 weeks ahead"))
        rows.append(row(fit(d, y, f"hcho_iqr + fire3 + {MET}"), "hcho_iqr", outcome=lab, model="Adjusted for vegetation fire"))
    out = pd.DataFrame(rows)
    out["iqr_ppb"] = iqr
    out.to_csv(RESULTS / "table1_clinical.csv", index=False)
    return out


def binned(p):
    rows = []
    rhs = f"ab0 + ab1 + ab3 + ab4 + {MET}"
    for y, lab in CLINICAL:
        d = p.dropna(subset=[y])
        for period, dd in [("All weeks", d), ("Influenza season", d[d.season]), ("Off-season", d[~d.season])]:
            f = fit(dd, y, rhs)
            for k in range(5):
                if k == 2:
                    rows.append(dict(outcome=lab, period=period, bin=BIN_LABELS[k], pct=0.0, lo=0.0, hi=0.0, p=np.nan,
                                     n=int((dd.abin == k).sum())))
                else:
                    r = row(f, f"ab{k}", outcome=lab, period=period)
                    rows.append(dict(outcome=lab, period=period, bin=BIN_LABELS[k], pct=r["pct"], lo=r["lo"], hi=r["hi"],
                                     p=r["p"], n=int((dd.abin == k).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "binned_effects.csv", index=False)
    return out


def exposure_response(p):
    lo, hi = p.anom.quantile([0.01, 0.99])
    grid = np.linspace(lo, hi, 101)
    b = dmatrix("cr(anom, df=4, constraints='center') - 1", p, return_type="dataframe")
    names = [f"sp{i}" for i in range(b.shape[1])]
    p = p.copy()
    p[names] = b.values
    D = np.asarray(build_design_matrices([b.design_info], {"anom": grid})[0]) - \
        np.asarray(build_design_matrices([b.design_info], {"anom": np.array([0.0])})[0])
    curves = []
    for y, lab in CLINICAL + [("l_covid", "COVID-19 ED visits"), ("l_rsv", "RSV ED visits")]:
        f = fit(p, y, f"{' + '.join(names)} + {MET}")
        coef = f.coef()[names].values
        V = pd.DataFrame(f._vcov, index=f.coef().index, columns=f.coef().index).loc[names, names].values
        est = D @ coef
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, V, D))
        curves.append(pd.DataFrame({"outcome": lab, "anomaly_ppb": grid, "pct": pct(est), "lo": pct(est - 1.96 * se),
                                    "hi": pct(est + 1.96 * se), "n": f._N}))
    out = pd.concat(curves)
    out.to_csv(RESULTS / "exposure_response.csv", index=False)
    return out


def specificity(p):
    rows = [row(fit(p, y, f"hcho_iqr + {MET}"), "hcho_iqr", outcome=lab)
            for y, lab in [("l_flu", "Influenza ED visits"), ("l_covid", "COVID-19 ED visits"), ("l_rsv", "RSV ED visits")]]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "specificity_ed.csv", index=False)
    return out


def wastewater_animals(p):
    w = p.dropna(subset=["ww_sites"])
    noh5 = w[w.h5_any != 1]
    rhs = f"hcho_iqr + {' + '.join(ANIMAL_TERMS)} + {MET}"
    rows = [row(fit(noh5, y, rhs), "hcho_iqr", base="10", outcome=lab, states=noh5.dropna(subset=[y]).state_fips.nunique())
            for y, lab in [("ww_a", "Wastewater influenza A"), ("ww_b", "Wastewater influenza B"),
                           ("ww_ab", "Wastewater influenza A + B")]]
    ww = pd.DataFrame(rows)
    ww.to_csv(RESULTS / "state_wastewater_hcho.csv", index=False)

    h5 = w[w.week_end >= "2024-05-11"].dropna(subset=["h5_any"])
    f = pf.feols(f"h5_any ~ any_dairy + any_poultry + any_wild | {FE}", data=h5, vcov=VCOV)
    t = f.tidy()
    rows = [dict(animal=k, pp=100 * t.loc[f"any_{k}", "Estimate"], lo=100 * t.loc[f"any_{k}", "2.5%"],
                 hi=100 * t.loc[f"any_{k}", "97.5%"], p=t.loc[f"any_{k}", "Pr(>|t|)"], n=f._N,
                 baseline_pct=100 * h5.h5_any.mean()) for k in ("dairy", "poultry", "wild")]
    an = pd.DataFrame(rows)
    an.to_csv(RESULTS / "animal_outbreaks_h5.csv", index=False)
    return ww, an


if __name__ == "__main__":
    p, iqr = load()
    pd.set_option("display.width", 200)
    print(f"IQR = {iqr:.2f} ppb; {p.state_fips.nunique()} states; {len(p)} state-weeks")
    print(main_estimates(p, iqr)[["outcome", "model", "pct", "lo", "hi", "p", "n"]].round(3).to_string(index=False))
    b = binned(p)
    print(b[b.bin == "< -0.3"].round(3).to_string(index=False))
    exposure_response(p)
    print(specificity(p)[["outcome", "pct", "lo", "hi", "p", "n"]].round(3).to_string(index=False))
    ww, an = wastewater_animals(p)
    print(ww[["outcome", "pct", "lo", "hi", "p", "n", "states"]].round(4).to_string(index=False))
    print(an.round(3).to_string(index=False))
