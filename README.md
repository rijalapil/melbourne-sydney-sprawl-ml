# 🛰️ Melbourne & Sydney Urban Sprawl ML Analytics

An end-to-end **geospatial machine-learning project & postcode-driven interactive web frontend** analyzing **historic vs. current urban development sprawl (2018 → 2025)** and forecasting **future urbanization risk (2025 → 2032)** across **Greater Melbourne (VIC)** and **Greater Sydney (NSW)**.

---

## Interactive Postcode Frontend (`app.py`)
Enter **any Australian postcode or suburb** (or click any of the 8 Melbourne & Sydney growth postcode presets: `3029`, `3978`, `3064`, `3335`, `2765`, `2557`, `2555`, `2179`) to inspect:
* **🗺️ Interactive Postcode Map:** Leaflet map with toggleable Historic vs. Current Sentinel-2 imagery, ML Detected Sprawl, Predicted 2032 Sprawl Risk Heatmap, Epistemic Uncertainty, DBSCAN Hotspots, and OpenStreetMap local services (schools, parks, healthcare, retail, transit).
* **🧠 ML Benchmark & 2032 Forecast Studio:** Live 4-model Spatial-CV vs. Random-CV leakage comparison, out-of-fold confusion matrix, held-out permutation feature importance, ROC curve, spatial drivers, and GeoJSON export of predicted high-risk zones.
* **📊 Land-Use & Sprawl Split:** Historic vs. Current land-cover composition, Infill vs. Greenfield Sprawl ratio, and 5×5 Land-Use Transition Matrix.
* **⚖️ Melbourne vs. Sydney Comparison:** Side-by-side benchmarking of any Melbourne postcode against any Sydney postcode.
* **📄 Exports:** One-click download of Markdown reports (`.md`), DBSCAN Hotspots (`.geojson` / `.csv`), and full ML metrics (`.json`).

```bash
streamlit run app.py
```

---

## Verified Benchmark Results: Melbourne (`3029`) vs. Sydney (`2765`)

### Greater Melbourne — Tarneit & Truganina (`3029`, City of Wyndham)
![Tarneit & Truganina 2018 vs 2025](docs/melbourne_tarneit_2018_2025.png)

### Greater Sydney — Marsden Park & Box Hill (`2765`, Blacktown / The Hills)
![Marsden Park & Box Hill 2018 vs 2025](docs/sydney_marsden_park_2018_2025.png)

| City | Corridor | Postcode | New Urban (ha) | Active Clearing (ha) | Greenfield Share | Winning ML Model | Spatial-CV F1 | 2032 Forecast (ROC-AUC) | High-Risk Land |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| **Melbourne** | Tarneit & Truganina (West) | `3029` | **650.4** | **119.3** | **58.7%** | `HistGradientBoosting` | `99.6%` | `RandomForest` (`0.714`) | **230.3 ha** |
| **Sydney** | Marsden Park & Box Hill (NW) | `2765` | **190.8** | **5.7** | **43.7%** | `HistGradientBoosting` | `99.7%` | `LogisticRegression` (`0.866`) | **117.2 ha** |

---

## 4-Model Spatial-CV vs. Random-CV Leakage Diagnostics
Comparing **Spatial Block Cross-Validation** (16 geographic blocks) against naive **Random Stratified CV** exposes spatial autocorrelation leakage (`MLPNeuralNet` drops **-13.6 pp** on unseen Melbourne blocks while gradient boosted trees generalize cleanly):

![ML Diagnostics — Tarneit & Truganina (3029)](docs/melbourne_ml_diagnostics.png)

---

## Predictive 2032 Sprawl Risk & Epistemic Uncertainty
**Melbourne West (`3029`) — `ROC-AUC = 0.714`, `230.3 ha` High-Risk Undeveloped Land**
![Melbourne 2032 Sprawl Forecast](docs/melbourne_sprawl_forecast.png)

**North West Sydney (`2765`) — `ROC-AUC = 0.866`, `PR-AUC = 0.632`, `117.2 ha` High-Risk Land**
![Sydney 2032 Sprawl Forecast](docs/sydney_sprawl_forecast.png)

---

## Completed Build Roadmap
- [x] **Step 1:** Project setup, corridor definitions & repository structure
- [x] **Step 2:** Swath-verified Sentinel-2 STAC fetcher, SCL cloud masking & UTM metric grid alignment
- [x] **Step 3:** 20-feature spectral & multi-scale spatial texture engineering (`src/features.py`)
- [x] **Step 4:** 4-model Spatial Block CV vs. Random CV benchmark & uncertainty mapping (`src/ml_benchmark.py`)
- [x] **Step 5:** Sprawl metrics, DBSCAN hotspot clustering & 2025 → 2032 risk forecasting (`src/change_detection.py`, `src/sprawl_forecast.py`)
- [x] **Step 6:** Postcode-driven interactive Streamlit + Folium frontend (`app.py`), CLI (`cli.py`) & full test suite

---

## Quickstart
```bash
git clone https://github.com/rijalapil/melbourne-sydney-sprawl-ml.git
cd melbourne-sydney-sprawl-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Launch the Postcode-Driven Interactive Frontend
streamlit run app.py

# 2. Run the Head-to-Head Melbourne vs. Sydney CLI Benchmark
python cli.py --compare-mel-syd --historic 2018 --current 2025

# 3. Run Automated Tests
pytest -v
```

---

## Repository Structure
```text
melbourne-sydney-sprawl-ml/
├── app.py                     # Postcode-driven interactive Streamlit + Folium + Plotly frontend
├── cli.py                     # Reproducible ML experiment runner & diagnostic figure generator
├── data/
│   └── corridors.json         # 8 Melbourne & Sydney growth corridors + ABS Census 2016/2021 ref
├── docs/                      # Verified Sentinel-2, ML diagnostics & 2032 forecast visuals
├── scripts/
│   └── fetch_step2_preview.py # Step 2 standalone satellite preview script
├── src/
│   ├── corridors.py           # Postcode/corridor resolver + WGS84 bbox + live Nominatim fallback
│   ├── satellite.py           # Swath-verified Sentinel-2 L2A STAC fetcher & UTM metric grid
│   ├── features.py            # 20 spectral & multi-scale spatial texture features
│   ├── ml_benchmark.py        # 4-model Spatial-CV vs Random-CV benchmark, permutation imp & entropy
│   ├── sprawl_forecast.py     # 13-driver spatial proximity 2025->2032 sprawl risk forecaster
│   ├── change_detection.py    # Sprawl quantification, infill/greenfield & DBSCAN hotspots
│   ├── osm.py                 # OpenStreetMap Overpass local amenity extractor
│   └── report.py              # Markdown, CSV, JSON, GeoJSON & city comparison builders
├── tests/
│   ├── test_step2_satellite.py
│   └── test_ml_pipeline.py
└── requirements.txt
```
