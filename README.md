# From Park to Pitch: Applying (Un)Supervised Learning to MLB Analytics

> Predicting batted ball outcomes and reclassifying pitch types using Statcast data from the 2021–2025 MLB seasons.
>
> **Authors:** Alex Yoon, Justin Tseng, Caroline Gaede | SIADS 696 · Spring 2026

---

## Problem Statement

Modern MLB generates an enormous volume of high-resolution data through Statcast, yet many analytical questions remain underexplored. This project tackles two:

1. **Supervised — Batted Ball Outcomes:** Can we accurately predict whether a batted ball results in a Single, Double, Triple, Home Run, or Out using launch, trajectory, and ballpark features?
2. **Unsupervised — Pitch Type Clustering:** Can data-driven clustering of pitch movement and spin reveal more meaningful pitch archetypes than traditional grip-based classifications?

---

## Dataset

| Source | What it contains |
|---|---|
| [pybaseball](https://github.com/jldbc/pybaseball) (Statcast) | Every pitch and batted ball, 2021–2025 seasons (~600k+ batted balls; 740k+ pitches in 2025 alone) |
| [Baseball Savant](https://baseballsavant.mlb.com/) | Park dimensions per season: fence distances, heights, playing field area, altitude |

### Features Used

**Supervised (batted ball classification)**
- Numerical: `launch_speed`, `launch_angle`, `spray_angle` (derived), `bat_speed`, `hc_x`, `hc_y`, `balls`, `strikes`, `outs_when_up`, park dimensions (LF/CF/RF distances & heights), `altitude`
- Binary: `on_1b`, `on_2b`, `on_3b`
- Categorical: `stand`, `p_throws`

**Unsupervised (pitch clustering)**
- `pfx_x` — horizontal movement (ft, catcher's perspective)
- `pfx_z` — vertical movement (ft, catcher's perspective)
- `release_speed` — velocity leaving pitcher's hand
- `release_spin_rate` — spin rate (RPM)
- `spin_axis` — spin axis in degrees (0–360)

---

## Approach

### Part A — Supervised Learning

Multiclass classification predicting one of five outcomes: Single, Double, Triple, Home Run, Out.

- **Preprocessing:** `SimpleImputer` (median for numerics, constant for categoricals), `StandardScaler`, `OneHotEncoder`. Spray angle derived from `hc_x`/`hc_y` using Bill Petti's formula.
- **Class imbalance:** Outs made up ~70% of data; balanced the dataset so hits and outs were equal proportions, preserving relative rarity of Triples and Home Runs.
- **Models evaluated:** Random Forest, HistGradientBoosting, XGBoost, LightGBM, LinearSVC, Logistic Regression
- **Hyperparameter tuning:** `RandomizedSearchCV` with 40–50 iterations (GridSearchCV was computationally prohibitive at 600k+ rows)
- **Evaluation metric:** F1-macro (weights all 5 classes equally, preventing bias toward the majority class)

### Part B — Unsupervised Learning

Clustering pitches by measurable movement rather than grip.

- **Algorithms:** K-Means, Agglomerative (Ward linkage), DBSCAN
- **Optimal cluster count:** Determined via elbow plot, silhouette score plot, and dendrogram
- **Validation:** Adjusted Rand Index (ARI) cross-model comparison, feature sensitivity analysis (drop-one-feature-at-a-time)
- **Note:** All clustering performed on a randomized subset due to compute constraints

---

## Key Findings

### Supervised

| Model | Accuracy | F1-Macro |
|---|---|---|
| Random Forest | 0.821 | 0.638 |
| LinearSVC | 0.517 | 0.363 |
| Logistic Regression | 0.465 | 0.373 |
| HistGradientBoosting | 0.805 | 0.650 |
| XGBoost | 0.835 | 0.649 |
| **LightGBM** | **0.822** | **0.651** |

**LightGBM was the best overall model**, achieving F1 scores of 0.95 (Out), 0.89 (Single), 0.88 (Double), 0.96 (Triple), and 0.97 (Home Run) on the full test set.

**Top 4 most predictive features** (capturing most model performance): `launch_angle`, `hc_y`, `hc_x`, `launch_speed`. Adding features beyond these 4 yielded minimal F1 gains while increasing training cost.

**Training size matters significantly** — F1-macro scaled from 0.65 at 10k rows to 0.88 at 300k rows, with no signs of diminishing returns at dataset size.

The model struggles with Doubles and Triples because placement alone can't fully predict those outcomes — baserunning speed and defensive positioning are missing features.

### Unsupervised

- **Optimal clusters: 5** (max silhouette score of 0.347 at k=5; significant dropoff beyond k=15)
- Despite Baseball Savant labeling 18 pitch types, movement data collapses into just 5 meaningful archetypes — many traditional pitch subtypes share the same effective movement profile
- **K-Means and Agglomerative produced consistent results** (ARI = 0.85); DBSCAN failed entirely (ARI ≈ 0.08 vs both other models)
- **`pfx_x` (horizontal movement) was the single most important clustering feature** — pitch location matters more than delivery mechanics (speed, spin rate, spin axis)
- Pitches are skewed negative in the Z direction, likely reflecting strategic decisions to avoid wild pitches and passed balls

---

## Repository Structure

```
projects/
├── Milestone1.ipynb                                    # EDA and initial analysis
├── code.ipynb                                          # Unsupervised pitch clustering
├── supervised.ipynb                                    # Supervised batted ball classification
├── datasets.zip                                        # Dataset (unzip before running)
├── Milestone 1, Taha Ziad, Zach Kemp, Alex Yoon.pdf   # Phase 1 report
└── Final Report_ From Park to Pitch.pdf                # Full final report
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/alexjbyoon/projects.git
cd projects

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn lightgbm xgboost pybaseball jupyter shap

# 3. Unzip the data
unzip datasets.zip

# 4. Run notebooks in order
jupyter notebook
```

Open and run in this sequence:
1. `Milestone1.ipynb` — exploratory data analysis
2. `code.ipynb` — unsupervised pitch clustering
3. `supervised.ipynb` — supervised batted ball outcome modeling

---

## Requirements

- Python 3.8+
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- `lightgbm`, `xgboost`
- `pybaseball` (for re-pulling Statcast data)
- `shap` (for model interpretability)
- `jupyter`
