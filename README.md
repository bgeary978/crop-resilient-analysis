# Crop Resilient Analysis

**Crop Resilient Analysis** is an Agile data analytics and machine learning web application that examines how historical Irish weather conditions relate to agricultural crop yields, and classifies annual crop yield performance (`Low`, `Normal`, `High`) from seasonal weather inputs.

The project combines historical weather station observations from **Met Éireann** with official crop yield datasets from the **Central Statistics Office (CSO)** and **FAOSTAT**, delivered through an interactive **Python Dash** web dashboard deployed to **AWS Elastic Beanstalk**.

---

## Live Deployment

- **AWS Elastic Beanstalk URL:** `http://crop-resilient-analysis-env.eba-jdjmbxpg.eu-west-1.elasticbeanstalk.com/`
- **Hosting & Region:** AWS Elastic Beanstalk (`eu-west-1`, Ireland)
- **Status Note:** The Elastic Beanstalk environment was provisioned and verified via our automated GitHub Actions CI/CD pipeline and subsequently spun down after testing and demonstration to avoid ongoing AWS hosting charges. Full local setup instructions are provided below.

---

## Key Features

### 1. Data Ingestion, Cleaning & Validation (Sprint 1)
- Imports and validates historical **Met Éireann** monthly weather records across five Irish stations: **Moore Park**, **Roches Point**, **Cork Airport**, **Valentia Observatory**, and **Ardfert**.
- Integrates official agricultural crop yield datasets from **CSO (`AQA04`, 2009–2025)** and **FAOSTAT (1961–present)** covering 9 Irish crops (Spring Barley, Winter Barley, Spring Wheat, Winter Wheat, Spring Oats, Winter Oats, Potatoes, Sugar Beet, and Beans & Peas).
- Standardises crop yield measurements into **tonnes/ha**, resolves missing values, removes duplicates, and flags anomalous weather readings.

### 2. Interactive Dash Visualisations (Sprint 2)
- **Data Explorer:** Searchable, filterable interactive tables comparing raw and cleaned weather and crop datasets.
- **Weather Trends:** Multi-station historical time-series charts for temperature, rainfall, sunshine hours, and wind gusts.
- **Crop Yield Trends:** Long-term yield trajectory visualisations across crop varieties and decades.
- **Weather vs. Yield Comparisons:** Dual-axis comparison charts overlaying seasonal weather anomalies (such as the 2018 summer drought) against annual harvest yields.

### 3. Knowledge Extraction & Machine Learning (Sprint 3)
- **Feature Engineering:** Aggregates monthly station observations into 12 agronomic seasonal features (`early_summer_rain_mm`, `summer_sunshine_hrs`, `drought_months`, seasonal temperatures, and maximum gusts).
- **Random Forest Classifier:** Trains and evaluates a 300-tree **Random Forest Classifier** (`updated_random_forest.py` / `updated_rf_model.joblib`) using chronological year splits (Train: 2009–2021, Test: 2022–2025) and 10-fold `GroupKFold` cross-validation to classify crop performance into `Low`, `Normal`, or `High` yield tiers.
- **Interactive "What-If" Simulator:** Allows users to adjust seasonal weather sliders in the web interface to explore predicted yield tiers, confidence probabilities, key weather drivers, and plain-English model limitations.

### 4. Automated CI/CD & Cloud Deployment
- **GitHub Actions (`.github/workflows/ci.yml`):** Automatically runs the full `pytest` automated test suite (87 unit and integration tests) on every push and pull request.
- **AWS Elastic Beanstalk Deployment:** Packages application bundles to Amazon S3 and deploys directly to `crop-resilient-analysis-env` (`eu-west-1`) using passwordless AWS IAM OIDC authentication.

---

## Repository Structure

| File / Directory | Description |
| :--- | :--- |
| `app.py` | Main Python Dash web application, layout, and reactive callbacks |
| `build_dataset.py` | Data cleaning, unit standardisation (`tonnes/ha`), and seasonal feature engineering |
| `dataset_final.csv` | Final processed modelling dataset (1,836 rows across 9 crops and 17 years) |
| `updated_random_forest.py` | Random Forest training pipeline, `GridSearchCV` tuning, and evaluation diagnostics |
| `updated_rf_model.joblib` | Serialised Random Forest classification model |
| `predict.py` | Inference logic and plain-language explanation helpers for the Dash UI |
| `tests/` & `test_*.py` | Automated unit and integration test suites executed via `pytest` |
| `.github/workflows/ci.yml` | GitHub Actions CI/CD pipeline for testing and AWS Elastic Beanstalk deployment |
| `requirements.txt` | Python dependencies required to run the app and tests |

---

## Local Setup & Running the Application

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/bgeary978/crop-resilient-analysis.git](https://github.com/bgeary978/crop-resilient-analysis.git)
   cd crop-resilient-analysis
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Launch the Dash web application:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:8050` in your web browser.

5. **Run the automated test suite:**
   ```bash
   python -m pytest -v
   ```

---

## Agile Methodology & Team

Developed for **COMP7039 – Agile Processes** across three one-week Scrum sprints (`107 / 107` story points completed), managed in **Jira**, documented in **Confluence**, and version-controlled on **GitHub** using feature branches (`feature/APPG5-*`) and pull requests:

- **Sprint 1 – Data Processing (4 Nov – 8 Nov 2026):** Data import, cleaning, unit conversion (`tonnes/ha`), and validation (`36 pts`).
- **Sprint 2 – Display Data (9 Nov – 15 Nov 2026):** Interactive Dash data tables, weather charts, crop yield charts, and comparison visualisations (`41 pts`).
- **Sprint 3 – Knowledge Extraction (16 Nov – 22 Nov 2026):** Seasonal feature engineering, Random Forest classification, plain-language insights, and AWS CI/CD deployment (`30 pts`).

| Team Member | Project Role |
| :--- | :--- |
| **Conor Dwyer** | Product Owner & DevOps / CI/CD |
| **Emmet Casey** | Sprint 1 Scrum Master & Documentation |
| **Oisin McCarthy** | Sprint 2 Scrum Master & Frontend / Dash |
| **Ben Geary** | Sprint 3 Scrum Master & Data / ML |
