# jobs-or-output

Code for the tables and figures of the paper. The data are not included and are available from the author on request.

## Run

Python 3.13. Place the data files in `data/`, then:

```bash
pip install -r requirements.txt
./run_all.sh
```

Input files:

- `data/raw/province_panel.xlsx`
- `data/man_corrections.csv`
- `data/source_additions.csv`
- `data/external/vnm_adm1.geojson` (geoBoundaries, gbOpen, VNM ADM1)

Results are written to `output/`.

## Scripts

| Script | Purpose |
| --- | --- |
| `00_build_panel.py` | Analysis panel and spatial weight matrices |
| `01_descriptives.py` | Summary statistics, regional means, dispersion of income |
| `02_growth_regressions.py` | Annual fixed-effects panel, heterogeneity, long differences |
| `03_gmm.py` | Dynamic panel GMM |
| `04_productivity_convergence.py` | Unconditional convergence regressions |
| `05_spatial.py` | Moran's I and spatial Durbin models |
| `06_robustness.py` | Robustness checks |
| `07_inference_checks.py` | HC3 and wild bootstrap inference, further checks |
| `08_export_latex.py` | LaTeX tables and numbers quoted in the text |
| `09_figures.py` | Figures |
| `config.py`, `plotstyle.py`, `regtable.py` | Shared settings and helpers |

## License

The code is released under the MIT License. See `LICENSE`.
