# HCHO-influenza-OneHealth

Analysis code for "Predicting US surface formaldehyde for a One Health view of influenza".

The scripts reproduce the state-level health analyses: associations of predicted surface formaldehyde (HCHO) with influenza in three human surveillance systems, wastewater influenza, and the association of animal H5N1 outbreaks with H5 detection in wastewater.

## Files

| File | Content |
|---|---|
| `main_analysis.py` | Main estimates, influenza season and off-season models, negative control (HCHO 2 weeks ahead), adjustment for vegetation fire, binned anomaly models, exposure-response curves, emergency department specificity (influenza, COVID-19, RSV), state-level wastewater influenza, and animal outbreaks and wastewater H5 |
| `supplementary_analysis.py` | Associations by HHS region with Driscoll-Kraay standard errors and a test of equal regional coefficients, and coefficients for vegetation fire |

## Data availability

All input data are publicly available from the sources listed in the manuscript (Table S4). The merged state-week analysis table (`data/state_week.csv`) and the daily 1 km surface HCHO predictions are available upon request for paper reviewers (see Contact).

## Requirements

Python 3.13 with pandas, numpy, patsy, scipy, and pyfixest 0.60.

```
pip install pandas numpy patsy scipy pyfixest==0.60.0
```

## Contact

Aodong Mei (Aodong.Mei@uth.tmc.edu)
