# 🛰️ Melbourne & Sydney Urban Sprawl ML Analytics

A geospatial machine-learning portfolio project analyzing **historic vs. current urban development sprawl** across **Greater Melbourne (VIC)** and **Greater Sydney (NSW)** growth corridors using free **Sentinel-2** satellite imagery, **OpenStreetMap**, and **ABS Census** reference data.

---

## Project Goals
1. **Satellite Land-Cover Segmentation:** Classify 20m Sentinel-2 imagery into 5 urban-planning classes (*Water, Tree Canopy / Bushland, Grassland / Paddock, Active Construction / Cleared Land, Urban / Built-Up*) using 20 spectral and multi-scale spatial texture features.
2. **Spatial Cross-Validation & Multi-Model Benchmarking:** Compare 4 ML model families (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLPNeuralNet`) under **Spatial Block CV** vs. **Random Stratified CV** to explicitly measure and prevent spatial data leakage.
3. **Bi-Temporal Sprawl Analytics (2018 → 2025):** Quantify newly urbanized hectares, separate **Greenfield Sprawl** from **Urban Infill**, measure tree-canopy change, and cluster expansion hotspots with **DBSCAN** into exportable GeoJSON polygons.
4. **Predictive Urban Sprawl Forecasting (2025 → 2032):** Train supervised spatial-growth models on observed `2018 → 2025` urbanization transitions (distance-to-urban-edge, multi-radius urban & construction density, vegetation cover) to forecast high-risk future development zones.
5. **Interactive Map & ML Dashboard:** Package the pipeline into an interactive **Streamlit + Folium** web app with side-by-side **Melbourne vs. Sydney** benchmarking.

---

## Target Study Corridors
| City | Growth Corridor | Postcode | Council / Region |
|---|---|---|---|
| **Melbourne (VIC)** | Tarneit & Truganina (West) | `3029` | City of Wyndham |
| **Melbourne (VIC)** | Clyde & Clyde North (South-East) | `3978` | City of Casey |
| **Melbourne (VIC)** | Craigieburn & Mickleham (North) | `3064` | City of Hume |
| **Melbourne (VIC)** | Rockbank & Plumpton (Outer West) | `3335` | City of Melton |
| **Sydney (NSW)** | Marsden Park & Box Hill (North West) | `2765` | Blacktown / The Hills |
| **Sydney (NSW)** | Oran Park & Gregory Hills (South West) | `2557` | Camden Council |
| **Sydney (NSW)** | Badgerys Creek & Bradfield (Aerotropolis) | `2555` | Liverpool / Penrith |
| **Sydney (NSW)** | Leppington & Austral (South West) | `2179` | Camden / Liverpool |

---

## Tech Stack
* **Satellite & Geospatial:** `pystac-client`, `rasterio`, `shapely`, `pyproj` (Element84 AWS STAC Sentinel-2 L2A)
* **Machine Learning:** `scikit-learn`, `scipy`, `numpy`, `pandas`
* **Visualization & Interactive Maps:** `streamlit`, `folium`, `streamlit-folium`, `plotly`, `matplotlib`
* **Testing & Reproducibility:** `pytest`, `git`

---

## Build Roadmap
- [x] **Step 1:** Project setup, corridor definitions & repository structure
- [x] **Step 2:** Swath-verified Sentinel-2 STAC fetcher, SCL cloud masking & UTM metric grid alignment
- [ ] **Step 3:** 20-feature spectral & multi-scale spatial texture engineering
- [ ] **Step 4:** 4-model Spatial Block CV vs. Random CV benchmark & uncertainty mapping
- [ ] **Step 5:** Sprawl metrics, DBSCAN hotspot clustering & 2025 → 2032 risk forecasting
- [ ] **Step 6:** Interactive Melbourne vs. Sydney Streamlit dashboard & test suite

---

## Step 2 Preview: Aligned 20m Sentinel-2 Composites (2018 vs. 2025)

**Greater Melbourne — Tarneit & Truganina (`3029`, `EPSG:32755`)**
![Step 2 Melbourne Sentinel-2 Preview](docs/step2_melbourne_2018_2025.png)

**Greater Sydney — Marsden Park & Box Hill (`2765`, `EPSG:32756`)**
![Step 2 Sydney Sentinel-2 Preview](docs/step2_sydney_2018_2025.png)

Run it yourself for any corridor:
```bash
PYTHONPATH=. python scripts/fetch_step2_preview.py --corridor mel-west --historic 2018 --current 2025
PYTHONPATH=. python scripts/fetch_step2_preview.py --corridor syd-northwest --historic 2018 --current 2025
pytest -v
```

---

## Repository Structure
```text
melbourne-sydney-sprawl-ml/
├── data/          # Curated Melbourne & Sydney corridor metadata & local STAC cache (ignored in git)
├── docs/          # Diagnostic plots, maps & benchmark figures
├── notebooks/     # Step-by-step exploratory & modeling notebooks
├── src/           # Modular Python ML & geospatial pipeline
├── tests/         # Automated pytest unit & integration tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Setup
```bash
git clone https://github.com/rijalapil/melbourne-sydney-sprawl-ml.git
cd melbourne-sydney-sprawl-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
