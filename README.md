# Transforming Banking Security: The Role of Deep Learning in Fraud Detection Systems

[![TAJET 2024](https://img.shields.io/badge/TAJET-2024-1f6feb)](https://doi.org/10.37547/tajet/Volume06Issue11-04)
[![DOI](https://img.shields.io/badge/DOI-10.37547%2Ftajet%2FVolume06Issue11--04-blue)](https://doi.org/10.37547/tajet/Volume06Issue11-04)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems/blob/main/notebooks/reproduce_paper.ipynb)
[![Tests](https://github.com/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems/actions/workflows/tests.yml/badge.svg)](https://github.com/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Md Al-Imran (Trine University), Eftekhar Hossain Ayon (Gannon University), Md Rashedul Islam
(Westcliff University), Fuad Mahmud (Gannon University), Sharmin Akter (St. Francis College),
Md Khorshed Alam (New Jersey City University), Md Tarek Hasan (New Jersey City University),
Sadia Afrin (Gannon University), Jannatul Ferdous Shorna (Florida Atlantic University) and
Md Munna Aziz (Westcliff University)

> **If you use this code or these results, please cite the paper:**
>
> M. Al-Imran, E. H. Ayon, M. R. Islam, F. Mahmud, S. Akter, M. K. Alam, M. T. Hasan, S. Afrin,
> J. F. Shorna and M. M. Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
> Detection Systems," *The American Journal of Engineering and Technology*, vol. 6, no. 11,
> pp. 20–32, 2024, doi: [10.37547/tajet/Volume06Issue11-04](https://doi.org/10.37547/tajet/Volume06Issue11-04).
> BibTeX is in [Citation](#citation).

Code, results and figures for the paper above: logistic regression, random forest, GBM, XGBoost and
a two-layer LSTM for detecting fraudulent transactions. The dataset used in the paper is not
publicly available; this repository therefore applies the described pipeline to the public [ULB
credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 real
card transactions, 492 frauds). It recreates the paper's results table and chart, re-runs the five
models under the paper's protocol and under a realistic time-ordered test, and adds an improved
detector. It is an independent reproduction maintained by Jannatul Ferdous Shorna, one of the
paper's authors; the paper's original code and data are not part of it.

**[Paper](https://doi.org/10.37547/tajet/Volume06Issue11-04)** | **[Results](#results)** |
**[Run in Colab](https://colab.research.google.com/github/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems/blob/main/notebooks/reproduce_paper.ipynb)** |
**[Method](#method-and-settings)** | **[Figures](#figure-gallery)** | **[Data](#data)** | **[Citation](#citation)**

![The paper's result chart, recreated three ways](figures/00_paper_figure_three_ways.png)

## Highlights

- **The paper's protocol reproduces paper-like numbers.** Balancing and PCA on the whole dataset
  before a random 80/20 split, as the methodology describes, gives every model 93–96% accuracy,
  96–99% precision and ROC AUC 0.98 on ULB. That test set is 50% fraud and about half of its frauds
  are synthetic SMOTE rows.
- **On a realistic time-ordered test, ranking holds but precision collapses.** Trained on the
  earliest 80% of transactions and tested on the latest 20% (75 frauds in 56,962 transactions), all
  five models reach ROC AUC 0.968–0.978, above every published AUC, but only 5–20% of their alerts
  are fraud.
- **The LSTM does not beat the tree models on this data.** Its average precision is 0.53, against
  0.74 for random forest and 0.73 for XGBoost.
- **An improved detector recovers the precision.** Training on every transaction with raw features
  and choosing the alert threshold on validation data gives 0.90 precision at 0.74 recall
  (F1 0.81), with 6 false alarms per test period instead of 249–1,322.
- Every figure is rebuilt from the stored results in about 20 seconds, with no dataset download and
  no model training.

## Quick start

```
git clone https://github.com/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems.git
cd Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems
pip install -r requirements.txt
python figures.py --results results --out figures
```

Or open the [Colab notebook](https://colab.research.google.com/github/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems/blob/main/notebooks/reproduce_paper.ipynb),
which needs no installation.

## Abstract

In the digital banking landscape, the increasing volume of online transactions has heightened the
risk of fraudulent activities, necessitating the development of more effective detection systems.
This study investigates the efficacy of various machine learning and deep learning algorithms in
identifying fraudulent transactions, emphasizing Long Short-Term Memory (LSTM) networks. We
implemented and evaluated multiple algorithms, including Logistic Regression, Random Forest,
Gradient Boosting Machines (GBM), and XGBoost, on a large-scale credit card transaction dataset. Our
results demonstrate that the LSTM model outperforms traditional machine learning algorithms,
achieving an accuracy of 98.5%, precision of 87.2%, recall of 85.0%, and an Area Under the Curve
(AUC) score of 0.94. These findings highlight the superior capability of LSTM networks to capture
complex patterns in sequential transaction data, making them an asset for real-time fraud detection
in banking. This research underscores the need for financial institutions to adopt advanced deep
learning techniques to enhance their fraud detection systems, thereby minimizing financial losses
and improving customer trust.

**Keywords:** Fraud Detection, Banking, Machine Learning, Deep Learning, Long Short-Term Memory
(LSTM), Credit Card Fraud, Transaction Analysis, Algorithm Comparison, Financial Security, Anomaly
Detection.

The abstract's numbers come from the paper's own data. The results below test the same models on
public data.

## Paper

| | |
|---|---|
| Title | Transforming Banking Security: The Role of Deep Learning in Fraud Detection Systems |
| Authors | Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter, Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna, Md Munna Aziz |
| Journal | The American Journal of Engineering and Technology (TAJET), The USA Journals, ISSN 2689-0984 |
| Volume, issue, pages | 6(11), 20–32 |
| Published | 2024 (printed date 06-11-2024), research article, open access |
| DOI | [10.37547/tajet/Volume06Issue11-04](https://doi.org/10.37547/tajet/Volume06Issue11-04) |
| Journal site | [theamericanjournals.com/index.php/tajet](https://www.theamericanjournals.com/index.php/tajet) |

| Author | Affiliation |
|---|---|
| Md Al-Imran | College of Graduate and Professional Studies, Trine University, USA |
| Eftekhar Hossain Ayon | Department of Computer & Info Science, Gannon University, Erie, Pennsylvania, USA |
| Md Rashedul Islam | Master of Business Administration, Westcliff University, Irvine, California |
| Fuad Mahmud | Department of Information Assurance and Cybersecurity, Gannon University, USA |
| Sharmin Akter | Department of Information Technology Project Management, St. Francis College, USA |
| Md Khorshed Alam | Department of Professional Security Studies, New Jersey City University, Jersey City, New Jersey, USA |
| Md Tarek Hasan | Department of Professional Security Studies, New Jersey City University, Jersey City, New Jersey, USA |
| Sadia Afrin | Department of Computer & Information Science, Gannon University, USA |
| Jannatul Ferdous Shorna | College of Engineering and Computer Science, Florida Atlantic University, Boca Raton, Florida |
| Md Munna Aziz | Master of Business Administration, Westcliff University, Irvine, California, USA |

The docstring at the top of every source file carries this citation and names the paper sections
that file implements.

## Method and settings

Section names and page numbers refer to the paper. Where the paper gives no value, the setting
below is this repository's choice.

### Data (Data Collection and Exploration, p. 24)

**Data availability.** The original study used an anonymized, multi-year banking transaction
dataset (Al-Imran et al., 2024, p. 24) that is not publicly available. To make the analysis
reproducible, this repository applies the same preprocessing, models and evaluation protocol to a
publicly available real-world benchmark: the ULB/Worldline credit-card fraud dataset
([Dal Pozzolo et al., 2015](#data)). It contains 284,807 transactions made by European
cardholders in September 2013, 492 of them fraudulent. Because the data differ, the results
reported here are not a direct replication of the published figures. They test whether the
published methodology and its conclusions hold on independent real-world data.

### Preprocessing (Data Preprocessing to Feature Selection and Dimensionality Reduction, pp. 24–25)

| Step | Paper | This repository | Code |
|---|---|---|---|
| Missing values | median for numerical, mode for categorical features; features above 50% missing excluded | ULB has no missing values (checked on load) | [transactions.py](transactions.py) |
| Categorical encoding | one-hot for nominal, label encoding for ordinal features | ULB has no categorical columns | [transactions.py](transactions.py) |
| Scaling | min–max to [0, 1] | `MinMaxScaler(clip=True)`, fitted on training rows | [transactions.py](transactions.py) |
| Correlated features | highly correlated features removed | one of each pair with \|r\| ≥ 0.95 dropped | [transactions.py](transactions.py) |
| PCA | components explaining the majority of the variance kept | 95% of the variance kept | [transactions.py](transactions.py) |
| Class imbalance | SMOTE on the fraud class and undersampling of the non-fraud class | legitimate rows undersampled to 2:1, then SMOTE to 1:1 | [transactions.py](transactions.py) |

### Models (Model Selection, pp. 25–26; Hyperparameters and Training, p. 28)

| Model | Paper | This repository | Code |
|---|---|---|---|
| Logistic regression | L2-regularized | L2, C = 1 | [run.py](run.py) |
| Random forest | bootstrap samples, random feature subsets, vote of the trees | 100 trees, strict majority vote | [run.py](run.py) |
| GBM | grid search over learning rate and number of trees | learning rate {0.05, 0.1} × trees {50, 100} | [run.py](run.py) |
| XGBoost | regularization and early stopping | depth 6, learning rate 0.1, early stopping | [run.py](run.py) |
| LSTM | two layers of 128 units, 30% dropout, 64-unit ReLU layer, sigmoid output, Adam (0.001), batch 64, 50 epochs with early stopping | same; input is the current transaction and the seven preceding ones | [neural.py](neural.py) |

### Training and evaluation (Model Training and Evaluation, p. 26; Performance Metrics, pp. 26–28)

| Item | Paper | This repository |
|---|---|---|
| Split | 80% training, 20% testing | three protocols, below |
| Tuning | cross-validation | validation periods or an inner split, below |
| Metrics | accuracy, precision, recall, F1, ROC AUC | the same, plus average precision, false alarms and bootstrap intervals |
| Alert threshold | not stated | 0.5 for the five models; chosen on validation data for the improved model |

| Protocol | Split | Balancing | Test set | Hyperparameters chosen on |
|---|---|---|---|---|
| Paper ([paper_protocol.py](paper_protocol.py)) | random 80/20 after balancing | scaling, correlation filter, PCA, undersampling to 2:1 and SMOTE to 1:1, all on the whole dataset | 394 rows, 50% fraud, about half of the frauds synthetic | inner 10% of the balanced training set (in place of the cross-validation the paper mentions) |
| Random ([paper_protocol.py](paper_protocol.py)) | random stratified 80/20 of real rows | training rows only | 56,962 rows, 98 frauds | inner split of real training rows |
| Chronological ([run.py](run.py)) | earliest 80% of transactions vs latest 20% | training rows only | 56,962 rows, 75 frauds | two earlier chronological validation periods |
| Improved ([improved.py](improved.py)) | 60% / 20% validation / 20% test, in time order | none; optional class weights (tuned) | the chronological test set | validation period |

The paper does not give its balancing ratios, GBM grid values, XGBoost settings, LSTM sequence
construction or decision threshold. Classical models see the current transaction; the LSTM sees it
with the seven preceding transactions.

## Results

### Key findings

1. **The paper's protocol reproduces paper-like numbers.** The methods section describes undersampling and SMOTE before an 80/20 split of "the balanced dataset". Read literally, scaling, the correlation filter, PCA and SMOTE are all fitted on every row before the split, and SMOTE interpolates between frauds that end up on both sides of it. Run that way on real ULB data, every model reaches 93–96% accuracy, 96–99% precision and ROC AUC 0.98 (panel B). That test set is 50% fraud, and on average 53% of its frauds are synthetic SMOTE rows ([figure 19](figures/19_test_set_composition.png)). Removing the synthetic rows barely changes the picture: on the remaining real test rows precision is still 0.92–0.98 ([paper_real_rows_summary.csv](results/tables/paper_real_rows_summary.csv)), because those rows are still 31–34% fraud. The high precision comes mainly from the test set's fraud rate.
2. **On a realistic holdout, ranking holds but precision collapses.** Trained on the earliest 80% of transactions and tested on the latest 20% (the last 7.7 of 48 hours: 75 frauds among 56,962 transactions), all five models rank fraud well (ROC AUC 0.968–0.978, above every published AUC) and catch 82–88% of frauds at the 0.5 threshold, yet only 5–20% of their alerts are fraud (panel C). Accuracy stays at 98–99.5% because a rule that never flags anything already scores 99.87%.
3. **The LSTM does not beat the tree models on this data.** Its average precision (0.53 ± 0.04) is below random forest (0.74) and XGBoost (0.73), and no better than the same network fed only the current transaction (0.55). ULB has no card identifier, so the LSTM's "sequence" is the stream of other customers' transactions.
4. **Most of the lost precision comes back by changing either the training data or the threshold.** The reproduced models train on an undersampled, SMOTE-balanced set that keeps 834 of 227,428 legitimate training transactions (0.37%), and they alert at 0.5. Training on every row instead (raw features, a tuned XGBoost, no undersampling or SMOTE) gives F1 0.79 ± 0.02 at 0.5. Keeping the original SMOTE-trained XGBoost and picking its threshold on validation data gives F1 0.81 on seed 42. The improved detector does both: 0.90 precision at 0.74 recall, F1 0.81 ± 0.01 over five seeds, and 6 false alarms per holdout instead of 249–1,322.

### Published vs re-run (results table, p. 28)

Cells: accuracy · precision · recall · F1 (all %) · ROC AUC. Re-run columns are means over five seeds (42, 1, 2, 3, 4) at threshold 0.5. The three columns use different test sets, so the comparison is descriptive. Full tables: [results/tables/protocol_summary.csv](results/tables/protocol_summary.csv).

| Model | Published (paper, p.28) | Paper protocol: balanced test | Chronological: real test |
|---|---|---|---|
| Logistic regression | 71.3 · 55.8 · 42.1 · 48.0 · 0.67 | 92.8 · 99.3 · 86.2 · 92.3 · 0.977 | 99.5 · 20.2 · 82.4 · 32.3 · 0.970 |
| Random forest | 88.6 · 78.5 · 73.3 · 75.8 · 0.81 | 95.6 · 98.9 · 92.2 · 95.4 · 0.984 | 98.9 · 10.1 · 85.6 · 17.9 · 0.972 |
| GBM | 90.2 · 81.3 · 76.5 · 78.8 · 0.85 | 94.9 · 97.4 · 92.2 · 94.7 · 0.984 | 97.7 · 4.9 · 88.0 · 9.3 · 0.970 |
| XGBoost | 92.5 · 84.5 · 80.2 · 82.3 · 0.87 | 94.0 · 97.2 · 90.7 · 93.8 · 0.978 | 97.8 · 5.0 · 87.7 · 9.5 · 0.978 |
| LSTM | 98.5 · 87.2 · 84.7 · 85.9 · 0.94 | 94.6 · 96.0 · 93.0 · 94.5 · 0.982 | 97.8 · 6.2 · 86.7 · 11.4 · 0.968 |

![Metrics under each protocol](figures/04_protocol_gap.png)

A third protocol, a random 80/20 split of the real transactions with balancing on training rows only, behaves like the chronological one (precision 4–10%, AUC 0.97). The drop in precision comes from the real fraud rate in the test set, not from the time ordering.

### Results chart (p. 29)

The paper's bar chart of the five models across the five metrics, redrawn from the published
values and from the two re-runs:

| Published | Paper protocol re-run | Chronological re-run |
|---|---|---|
| ![Published](figures/01_paper_figure_published.png) | ![Paper protocol](figures/02_paper_figure_paper_protocol.png) | ![Chronological](figures/03_paper_figure_chronological.png) |

### Improved detector

[improved.py](improved.py) fits on the earliest 60% of transactions, uses the next 20% as a validation period and scores the same final 20% holdout as above. Candidates are logistic regression and XGBoost, each with and without class weighting (XGBoost over a grid of depth and positive-class weight, with early stopping), and the average of the best of each, all on the raw inputs (`V1`–`V28`, log amount, time of day). Validation average precision picks the model (XGBoost in four seeds, the blend in one; at their thresholds the two flag exactly the same transactions in every seed), and validation F1 picks the alert threshold. Test labels play no part in either choice.

| Model | Threshold | Precision | Recall | F1 | Average precision | False alarms | Frauds caught |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.5 | 0.202 ± 0.028 | 0.824 ± 0.015 | 0.323 ± 0.035 | 0.612 ± 0.012 | 249 | 61.8 of 75 |
| Random forest | 0.5 | 0.101 ± 0.028 | 0.856 ± 0.011 | 0.179 ± 0.044 | 0.738 ± 0.024 | 616 | 64.2 of 75 |
| GBM | 0.5 | 0.049 ± 0.008 | 0.880 ± 0.013 | 0.093 ± 0.015 | 0.702 ± 0.053 | 1,322 | 66.0 of 75 |
| XGBoost | 0.5 | 0.050 ± 0.009 | 0.877 ± 0.015 | 0.095 ± 0.016 | 0.730 ± 0.029 | 1,269 | 65.8 of 75 |
| LSTM | 0.5 | 0.062 ± 0.028 | 0.867 ± 0.016 | 0.114 ± 0.048 | 0.527 ± 0.039 | 1,233 | 65.0 of 75 |
| **Improved model** | validation F1 (0.78–0.96) | **0.902 ± 0.011** | 0.739 ± 0.015 | **0.812 ± 0.013** | **0.799 ± 0.008** | **6** | 55.4 of 75 |

Mean ± sd over five seeds on the chronological holdout; the improved row uses the validation-selected model of each seed. Source: [chronological_by_seed.csv](results/tables/chronological_by_seed.csv), [improved_by_seed.csv](results/tables/improved_by_seed.csv).

![Improved model vs reproduced models](figures/14_improved_vs_reproduced.png)

Each route alone gets most of the gain. Training on every row (raw features, tuned XGBoost, no undersampling or SMOTE) without a tuned threshold: the improved XGBoost at 0.5 already reaches precision 0.84, recall 0.75 and F1 0.79 ± 0.02 with 11 false alarms ([improved_summary.csv](results/tables/improved_summary.csv)). Keeping the original training and tuning only the threshold: the [development study](development.py) refits 12 candidates on the same earliest 60% (the original SMOTE-trained models plus raw-feature XGBoost and LSTM variants) and picks model and threshold by F1 on the second half of the validation period (33 frauds). It selects the original SMOTE-trained XGBoost, which reaches precision 0.875, recall 0.747 and F1 0.806 with 8 false alarms on the seed-42 holdout ([results/development/selected.csv](results/development/selected.csv)). The improved model adds a little on top: F1 0.818 for seed 42. Its ranking gain is small and uncertain. On the same 1,000 bootstrap resamples, its average precision exceeds random forest's by 0.030 [−0.023, 0.091], GBM's by 0.031 [−0.003, 0.068] and XGBoost's by 0.051 [−0.005, 0.118]; all three intervals include zero ([bootstrap_paired_seed42.csv](results/tables/bootstrap_paired_seed42.csv)). Its F1 gain at the chosen operating points is large in every resample.

Figure 20 shows the four combinations side by side for XGBoost fitted on the earliest 60% (seed-42 holdout, [gain_decomposition_seed42.csv](results/tables/gain_decomposition_seed42.csv)). F1 is 0.12 with SMOTE and threshold 0.5. It rises to 0.81 when only the threshold changes, to 0.78 when only the training changes, and to 0.82 with both. "Training" bundles several changes: every row instead of undersampling and SMOTE, raw features instead of PCA, and a separately tuned, class-weighted XGBoost. The SMOTE model's threshold is chosen on the second half of the validation period (33 frauds), the other on the whole period (57 frauds).

![Which change recovers precision](figures/20_gain_decomposition.png)

The higher threshold trades recall for precision. On the seed-42 holdout the improved model flags 62 transactions and catches 56 frauds worth 53% of the fraud amount; the reproduced XGBoost flags 1,137 and catches 66 frauds worth 78% ([fraud_amount_seed42.csv](results/tables/fraud_amount_seed42.csv)). Ranking quality is close. Reviewing the 50 highest-scored transactions, the improved model finds 48 frauds and the best reproduced model 47; at 100 alerts the counts are 59 and 60 (random forest), and beyond a few hundred alerts the reproduced models find slightly more:

![Frauds caught per alert budget](figures/13_alert_budget.png)

## Results by seed

Average precision · F1 on the chronological holdout (75 frauds in 56,962 transactions) for each
seed. The five paper models alert at 0.5; the improved model uses its validation-selected model and
threshold. Source: [chronological_by_seed.csv](results/tables/chronological_by_seed.csv),
[improved_by_seed.csv](results/tables/improved_by_seed.csv).

| Seed | Logistic | RF | GBM | XGBoost | LSTM | Improved (model) | Improved false alarms |
|---|---|---|---|---|---|---|---|
| 42 | 0.619 · 0.376 | 0.761 · 0.230 | 0.761 · 0.098 | 0.740 · 0.109 | 0.569 · 0.142 | 0.791 · 0.818 (XGBoost) | 6 |
| 1 | 0.628 · 0.302 | 0.719 · 0.156 | 0.653 · 0.104 | 0.690 · 0.078 | 0.541 · 0.095 | 0.798 · 0.832 (XGBoost) | 5 |
| 2 | 0.602 · 0.286 | 0.724 · 0.121 | 0.656 · 0.068 | 0.753 · 0.081 | 0.526 · 0.051 | 0.812 · 0.803 (blend) | 7 |
| 3 | 0.601 · 0.318 | 0.720 · 0.175 | 0.686 · 0.091 | 0.758 · 0.114 | 0.463 · 0.102 | 0.799 · 0.800 (XGBoost) | 6 |
| 4 | 0.607 · 0.334 | 0.767 · 0.215 | 0.756 · 0.103 | 0.710 · 0.094 | 0.535 · 0.178 | 0.796 · 0.809 (XGBoost) | 6 |

Each seed has its own folder of row-level predictions and metrics:
`results/chronological/seed<s>/`, `results/paper/seed<s>/`, `results/random/seed<s>/` and
`results/improved/seed<s>/`.

## Figure gallery

All figures are drawn by [figures.py](figures.py) from the files in [results/](results), in the same Kaggle run. Figures 06–10, 12, 13, 15–18 and 20 use the seed-42 holdout.

| Figure | What it shows |
|---|---|
| [00 Paper chart, three ways](figures/00_paper_figure_three_ways.png) | The paper's chart: published values, paper protocol and chronological re-runs in one panel |
| [01](figures/01_paper_figure_published.png), [02](figures/02_paper_figure_paper_protocol.png), [03](figures/03_paper_figure_chronological.png) | The paper's chart: published values, paper protocol re-run, chronological re-run |
| [04 Protocol gap](figures/04_protocol_gap.png) | Each metric under each protocol |
| [05 Dataset overview](figures/05_dataset_overview.png) | Class balance, amounts, fraud over the two days and the evaluation split |
| [06 ROC and PR curves](figures/06_roc_pr_curves.png) | ROC with log-scaled false positive rate, precision–recall with AP |
| [07 Confusion matrices](figures/07_confusion_matrices.png) | Counts and class shares at each operating threshold |
| [08 Threshold sweep](figures/08_threshold_sweep.png) | Precision, recall and F1 against the alert threshold |
| [09 Calibration](figures/09_calibration.png) | Predicted vs observed fraud rate; balanced training overstates risk |
| [10 Score distributions](figures/10_score_distributions.png) | Scores of legitimate and fraudulent transactions |
| [11 Seed stability](figures/11_seed_stability.png) | Spread over five seeds |
| [12 Bootstrap intervals](figures/12_bootstrap_intervals.png) | 95% intervals for AP, AUC and F1 from 1,000 resamples |
| [13 Alert budget](figures/13_alert_budget.png) | Frauds caught for a given number of reviewed alerts |
| [14 Improved vs reproduced](figures/14_improved_vs_reproduced.png) | The improved detector against the five paper models |
| [15 SHAP summary](figures/15_shap_summary.png) | Feature contributions of the improved XGBoost (`V4`, `V14` and `V12` lead) |
| [16 LSTM learning curves](figures/16_lstm_learning_curves.png) | Training loss and validation AP per epoch |
| [17 Alerts](figures/17_alerts.png) | Frauds caught and legitimate transactions flagged |
| [18 Accuracy paradox](figures/18_accuracy_paradox.png) | A rule that never flags fraud beats every reproduced model on accuracy |
| [19 Test set composition](figures/19_test_set_composition.png) | Real vs SMOTE-generated frauds in the paper-protocol test set |
| [20 Gain decomposition](figures/20_gain_decomposition.png) | SMOTE vs every-row training, crossed with threshold 0.5 vs validation threshold |

<p align="center"><img src="figures/15_shap_summary.png" width="85%" alt="SHAP summary"></p>

<details>
<summary>Data and evaluation diagnostics (figures 05–12)</summary>

![Dataset overview](figures/05_dataset_overview.png)
![ROC and PR curves](figures/06_roc_pr_curves.png)
![Confusion matrices](figures/07_confusion_matrices.png)
![Threshold sweep](figures/08_threshold_sweep.png)
![Calibration](figures/09_calibration.png)
![Score distributions](figures/10_score_distributions.png)
![Seed stability](figures/11_seed_stability.png)
![Bootstrap intervals](figures/12_bootstrap_intervals.png)

</details>

<details>
<summary>Models and alerts (figures 16–19)</summary>

![LSTM learning curves](figures/16_lstm_learning_curves.png)
![Alerts](figures/17_alerts.png)
![Accuracy paradox](figures/18_accuracy_paradox.png)
![Test set composition](figures/19_test_set_composition.png)

</details>

## Reproduce the tables and figures

```
python figures.py --results results --out figures
```

This reads the stored results, so it needs no dataset and no model training, and it finishes in
about 20 seconds. The same check runs on GitHub after every push
([.github/workflows/tests.yml](.github/workflows/tests.yml)), together with the unit tests. The
[Colab notebook](notebooks/reproduce_paper.ipynb) runs it in the browser.

| Paper | Output |
|---|---|
| Results table (p. 28), published values | `results/tables/protocol_summary.csv` (`protocol = published`), `PAPER` in [report.py](report.py) |
| Results table (p. 28), re-run with the paper's protocol | `results/tables/paper_by_seed.csv`, `results/tables/protocol_summary.csv` (`paper`) |
| Results table (p. 28), re-run on the time-ordered test | `results/tables/chronological_by_seed.csv`, `results/tables/protocol_summary.csv` (`chronological`) |
| Results table (p. 28), random split of real transactions | `results/tables/random_by_seed.csv`, `results/tables/protocol_summary.csv` (`random`) |
| Results chart (p. 29) | `figures/00_paper_figure_three_ways.png` to `figures/03_paper_figure_chronological.png` |
| Whether each published row fits one test set | `results/chronological/seed42/consistency.csv`, `paper_checks()` in [report.py](report.py) |
| Methodology, preprocessing and balancing (pp. 24–25) | [transactions.py](transactions.py), [paper_protocol.py](paper_protocol.py) |
| Model Selection, Hyperparameters and Training (pp. 25–28) | [run.py](run.py), [neural.py](neural.py) |
| Test-set composition of the paper's protocol | `results/tables/paper_info.csv`, `results/tables/paper_real_rows_summary.csv` |
| Improved detector (not in the paper) | `results/improved/`, `results/tables/improved_summary.csv` |

## Reproducibility and checks

- All results and figures come from one private Kaggle CPU run (code hash `b232fb0b9a0a`, a SHA-256 over the ten pipeline scripts and requirements.txt, Python 3.12.3, package versions in [results/environment.txt](results/environment.txt), 47 minutes, [run_info.json](results/run_info.json)).
- Seeds change model randomness (SMOTE, forest bootstraps, network initialisation, subsampling), not the chronological split. In the paper and random protocols the seed also changes the split. The improved logistic regression is deterministic, so its scores are the same in every seed.
- [test_bank.py](test_bank.py) runs 10 unit tests, including leakage and tie-handling checks. They passed in the Kaggle run ([results/kaggle_log.json](results/kaggle_log.json)).

## Limitations

- The ULB data differ from the dataset used in the paper, which is not publicly available, so these runs can neither confirm nor refute the published figures on that dataset.
- The holdout has 75 frauds, so intervals are wide ([figure 12](figures/12_bootstrap_intervals.png)): all ROC AUC intervals overlap.
- The chronological holdout was examined in an earlier analysis before the improved model was designed. Its model and threshold were chosen on the validation period only, but the holdout is not untouched.
- In the random protocol the LSTM's eight-event windows can include test transactions as context (their features, never their labels), and ULB's duplicate rows can fall on both sides of the split.
- The min–max scaler clips inputs to the training range, so the `elapsed` time feature is constant across the chronological test period. The improved model uses time of day instead.
- The published table is hard to reconcile with a single test set: the accuracy, precision and recall in each row imply fraud rates between 5% and 31% ([consistency check](results/chronological/seed42/consistency.csv)).
- The paper reports two LSTM recall values: 85.0% in the abstract and on p. 29, and 84.7% in the results table on p. 28. This repository compares against the table.

## Repository layout

```
transactions.py           loading and checks, causal 8-event windows, scaling and PCA on training rows, undersampling + SMOTE
run.py                    chronological protocol: folds, logistic regression, random forest, GBM (grid), XGBoost (early stopping)
neural.py                 two-layer LSTM (128 units, dropout 0.3, dense 64, Adam 1e-3, batch 64) and a current-event-only control
report.py                 metrics, row-level predictions, the published table (PAPER) and its consistency checks
paper_protocol.py         paper-literal protocol (balance, then random 80/20 split) and a random-split protocol
improved.py               improved detector: raw features, tuned class weighting, validation-only model and threshold
development.py            validation-only calibration and operating-point study
analysis.py               seed summaries, protocol table, bootstrap intervals, dataset tables
figures.py                draws every figure in figures/ from results/
test_bank.py              unit tests (leakage, tie handling, metric algebra, network shape)
notebooks/reproduce_paper.ipynb
                          Colab notebook: rebuilds the figures and shows the main tables
results/
  chronological/seed<s>/  time-ordered protocol: metrics, row-level predictions, LSTM histories
  paper/seed<s>/          paper-literal protocol
  random/seed<s>/         random split of real transactions
  improved/seed<s>/       improved detector, its selection and SHAP values (seed 42)
  development/            validation-only threshold study
  tables/                 every table behind the README and the figures
figures/                  figures 00 to 20
data/                     place creditcard.csv here (not included, see Data)
.github/workflows/tests.yml
                          unit tests and figure rebuild on every push
```

## Installation

Python 3.12.

```
git clone https://github.com/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems.git
cd Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "torch==2.9.1+cpu" --index-url https://download.pytorch.org/whl/cpu   # macOS: pip install torch==2.9.1
```

PyTorch is needed only to train the LSTM; rebuilding the figures does not use it.

## Run the experiments

The stored `results/` and `figures/` come from one Kaggle CPU session with the
`mlg-ulb/creditcardfraud` dataset attached. It installed [requirements.txt](requirements.txt) and
CPU PyTorch in a Python 3.12 virtual environment and ran the commands below in order; its console
log is [results/kaggle_log.json](results/kaggle_log.json). The same commands run locally on CPU, with
the dataset saved as `data/creditcard.csv` ([Data](#data)):

```bash
export PYTHONHASHSEED=0 BANK_FORCE_CPU=1
python test_bank.py
for s in 42 1 2 3 4; do python -u run.py --out results/chronological/seed$s --seed $s; done
python development.py fit --base results/chronological/seed42 --out results/development
python development.py evaluate --base results/chronological/seed42 --out results/development
python paper_protocol.py --out results --seeds 42 1 2 3 4
python improved.py --out results/improved --seeds 42 1 2 3 4
python analysis.py --results results
python figures.py --results results --out figures
```

Every script reads `data/creditcard.csv` by default; pass `--data path/to/creditcard.csv` to use
another location. The loader checks the file's SHA-256 against version 3 of the dataset.

## Data

The ULB / Worldline credit-card fraud dataset, version 3
([kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)):
two days of European card transactions from September 2013, collected during a research
collaboration of Worldline and the Machine Learning Group of ULB (Université Libre de Bruxelles).

| Column | Content |
|---|---|
| `Time` | seconds since the first transaction (0 to 172,792) |
| `V1`–`V28` | anonymised PCA components of the original features |
| `Amount` | transaction amount |
| `Class` | 1 for fraud (492 rows), 0 otherwise (284,315 rows) |

The file has no card or account identifier, so the LSTM's history is the stream of preceding
transactions, not a per-card history. It has no missing values and 1,081 duplicate rows. The data
is not redistributed here. Download `creditcard.csv` from the Kaggle page above into `data/`;
the Kaggle run read the same file as an attached dataset. License on Kaggle: Open Database License for the database and Database
Contents License for its contents.

Please cite the dataset when you use it, as its authors request:

A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with
Undersampling for Unbalanced Classification," in *Symposium on Computational Intelligence and Data
Mining (CIDM)*, IEEE, 2015.

## Citation

M. Al-Imran, E. H. Ayon, M. R. Islam, F. Mahmud, S. Akter, M. K. Alam, M. T. Hasan, S. Afrin,
J. F. Shorna and M. M. Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
Detection Systems," *The American Journal of Engineering and Technology*, vol. 6, no. 11,
pp. 20–32, 2024, doi: [10.37547/tajet/Volume06Issue11-04](https://doi.org/10.37547/tajet/Volume06Issue11-04).

```bibtex
@article{alimran2024transforming,
  title   = {Transforming Banking Security: The Role of Deep Learning in Fraud Detection Systems},
  author  = {Al-Imran, Md and Ayon, Eftekhar Hossain and Islam, Md Rashedul and Mahmud, Fuad and
             Akter, Sharmin and Alam, Md Khorshed and Hasan, Md Tarek and Afrin, Sadia and
             Shorna, Jannatul Ferdous and Aziz, Md Munna},
  journal = {The American Journal of Engineering and Technology},
  volume  = {6},
  number  = {11},
  pages   = {20--32},
  year    = {2024},
  issn    = {2689-0984},
  doi     = {10.37547/tajet/Volume06Issue11-04}
}

@inproceedings{dalpozzolo2015calibrating,
  title     = {Calibrating Probability with Undersampling for Unbalanced Classification},
  author    = {Dal Pozzolo, Andrea and Caelen, Olivier and Johnson, Reid A. and Bontempi, Gianluca},
  booktitle = {Symposium on Computational Intelligence and Data Mining (CIDM)},
  publisher = {IEEE},
  year      = {2015}
}
```

GitHub's "Cite this repository" button gives the paper citation from [CITATION.cff](CITATION.cff).

## Related work by the authors

Other studies by the authors on machine learning for fraud, credit and security data:

- M. Islam, S. Rahman, S. A. Niha, M. A. S. Abid, J. F. Shorna, M. T. Hasan and M. S. Jaman,
  "A Data-Driven Leveraging Random Forest Framework for Credit Card Fraud Detection," in *2026 IEEE
  18th International Conference on Computational Intelligence and Communication Networks (CICN)*,
  pp. 1856–1861, 2026, doi: [10.1109/CICN70047.2026.11594295](https://doi.org/10.1109/CICN70047.2026.11594295).
- Q. G. Nguyen, L. H. Nguyen, M. M. Hosen, M. Rasel, J. F. Shorna, M. S. Mia and S. I. Khan,
  "Enhancing Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models
  for Credit Default Prediction," *The American Journal of Applied Sciences*, vol. 7, no. 1,
  pp. 21–30, 2025, doi: [10.37547/tajas/Volume07Issue01-04](https://doi.org/10.37547/tajas/Volume07Issue01-04).
- F. Mahmud, Badruddowza, M. S. U. Sarker, A. Al Mamun, M. K. Alam, M. T. Hasan,
  M. Z. M. E. Choudhury and J. F. Shorna, "Advancements in Airline Security: Evaluating Machine
  Learning Models for Threat Detection," *The American Journal of Engineering and Technology*,
  vol. 6, no. 10, pp. 86–99, 2024, doi: [10.37547/tajet/Volume06Issue10-10](https://doi.org/10.37547/tajet/Volume06Issue10-10).

## Contact

Jannatul Ferdous Shorna, jshorna2022@fau.edu

## License

Code: MIT, see [LICENSE](LICENSE). The paper and the dataset keep their own licenses.
