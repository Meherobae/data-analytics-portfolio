# Data Analytics Portfolio | Abhijeet Singh

Three applied projects covering exploratory data analysis, business insights and machine learning. Each project includes a reproducible Python workflow, measurable findings and business recommendations.

**Focus:** Data Analyst · Business Analyst · Data Science

| Project | Domain | Techniques | Key result |
|---|---|---|---|
| [Bank marketing analysis](bank-marketing-analysis/analysis.py) | Banking / customer analytics | Data cleaning, segmentation, KPI reporting | 11.52% overall subscription rate |
| [FIFA player analysis](fifa-player-analysis/analysis.py) | Sports analytics | Data quality, EDA, feature engineering | 13,657 unique player records after deduplication |
| [Car price prediction](car-price-prediction/analysis.py) | Automotive pricing | Regression, preprocessing, cross-validation | Holdout R² = 0.954, MAE = 1,346.93 |

## 1. Bank marketing analysis

**Business question:** Which customer segments and previous campaign outcomes are associated with term-deposit subscription?

- Parsed 4,521 records with 17 fields, resolving a CSV export that wrapped each semicolon-delimited record in quotes.
- Converted the subscription outcome to a binary KPI; separated the `pdays = -1` sentinel (no prior contact) from meaningful elapsed days.
- Compared subscription rates by campaign outcome, contact channel, season and previous contact history.
- Generated segment tables and charts to communicate differences.

| Segment | Customers | Subscription rate |
|---|---:|---:|
| All customers | 4,521 | 11.52% |
| Previously contacted | 816 | 22.5% |
| No previous contact | 3,705 | 9.1% |
| Previous successful campaign | 129 | 64.3% |
| Previous failed campaign | 490 | 12.9% |

**Recommendation:** Test follow-up campaigns for previously engaged customers, while accounting for campaign costs and selection bias. These are historical associations, not causal estimates. Do not use demographic attributes to unfairly exclude customers.

## 2. FIFA player analysis

**Business question:** How can a scouting team use player ratings, age and value to identify promising prospects?

- Audited 25,490 rows and removed 11,833 repeated player IDs, retaining 13,657 unique players.
- Parsed abbreviated euro values and wages; engineered the difference between potential and overall rating.
- Analysed player ratings, age groups and the relationship between overall rating and estimated market value.
- Generated a scouting shortlist for players aged 23 or younger with potential of at least 80 and a positive estimated value of no more than €5 million.

| Metric | Observed value |
|---|---:|
| Average overall rating | 66.21 |
| Average potential rating | 71.31 |
| Mean potential gap, ages 16–20 | 13.70 |
| Pearson correlation, overall vs. value | 0.627 |
| Shortlist size | 431 |

**Recommendation:** Use the shortlist as a first-stage screening tool and combine it with real-world scouting judgment. Game ratings and estimated in-game values are not proof of real player performance.

## 3. Car price prediction

**Business question:** Can vehicle specifications support a baseline estimate of automobile prices and reveal useful pricing patterns?

- Examined 205 observations and 26 fields; no missing values or exact duplicates in the supplied dataset.
- Extracted and normalised brand names; removed the unique identifier.
- Used a scikit-learn pipeline with numeric scaling, categorical encoding and imputation. Split data into 80% train and 20% holdout.
- Selected among three models by five-fold mean absolute error (MAE) on training data only.

| Model | Training cross-validation MAE |
|---|---:|
| Median baseline | 5,580.75 |
| Ridge regression | 1,973.48 |
| Random forest | 1,708.36 |

**Selected model:** Random forest.

| Holdout metric | Result |
|---|---:|
| MAE | 1,346.93 |
| RMSE | 1,907.86 |
| R² | 0.954 |

Engine size (r = 0.874), curb weight (r = 0.835) and horsepower (r = 0.808) showed strong positive correlations with price. Correlation is not causation. With only 205 records, the holdout result is preliminary; validation on newer, larger market data is required before operational use.

## Reproduce the projects

Python 3.10+ recommended. Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Obtain authorized copies of the source datasets and run from the repository root:

```bash
python bank-marketing-analysis/analysis.py path/to/bank.csv --output outputs/bank
python fifa-player-analysis/analysis.py path/to/fifa.csv --output outputs/fifa
python car-price-prediction/analysis.py path/to/CarPrice_Assignment.csv --output outputs/car
```

Each script writes charts or tabular results to the specified output folder. The car model uses random seed 42 to support reproducibility. Small numerical differences are possible across package versions.

## Data provenance and limitations

The input files are from supplied educational case-study datasets: `bank.csv`, `fifa.csv`, and `CarPrice_Assignment.csv`. Their exact redistribution terms have not been verified, so raw records, original training assignments, and images are deliberately excluded. The figures above were calculated from the supplied files. This is a learning portfolio, not production work or evidence of commercial results. The analyses and documentation were developed with AI assistance and should be reviewed and practised before interview discussions.

## Connect

[LinkedIn — Abhijeet Singh](https://www.linkedin.com/in/abhijeetsinghvns/)
