# Predicting Credit Risk Beyond Credit Scores

Predicting loan default on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset, and testing whether additional applicant data (application details, credit bureau history and previous loan applications) adds statistically significant predictive power beyond external credit scores.

*Graduate final project for CIS 581: Computational Learning. 
Author: Todd Sekmistrz.*

## Key results

- **XGBoost reached a test ROC AUC of 0.772**, compared with 0.724 for a logistic regression that uses only the three external credit scores (`EXT_SOURCE_1` to `EXT_SOURCE_3`).
- **The improvement is statistically significant.** A paired bootstrap on the held-out test set gave a gain of +0.0485 ROC AUC, with a 95% confidence interval of +0.044 to +0.053. XGBoost also beat the best logistic regression model by +0.011 (95% CI +0.009 to +0.014).
- **Most of the gain came from the application data and a stronger model.** In cross-validation, ROC AUC rose from 0.722 for the credit-score baseline to 0.757 for XGBoost on the application data. Engineered and credit bureau features raised it to 0.765, and previous applications to 0.770.
- **Credit scores still matter most.** The average of the three external credit scores was the top feature in both tree ensembles. The additional data is best used to supplement credit scores, not to replace them.

## The business problem

Home Credit lends to many people with little or no credit history. Without a reliable picture of an applicant's risk, a lender either approves loans that are never repaid or turns away customers who would have repaid. Home Credit collected additional application, credit bureau and loan history data and released it as a Kaggle competition.

This project tested **whether that extra data, combined with machine learning, measurably improves default prediction compared with external credit scores alone.**

## Data

| Table | Contents | Rows used |
|---|---|---|
| `application_train.csv` | Main loan applications: 121 features, target = defaulted (1) or repaid (0) | 307,511 applications |
| `bureau.csv` | Applicants' loans with other lenders, as reported to the credit bureau | Aggregated to one row per applicant |
| `previous_application.csv` | Applicants' previous applications with Home Credit | Aggregated to one row per applicant |

- **Heavily imbalanced:** only about 8% of applicants default. A model that approves everyone is 91.9% accurate but useless, so I used **ROC AUC** as the primary metric.
- **Split:** I made a stratified 80/20 split. That gave 246,008 applications for training and model selection, and 61,503 held out as a test set that was used only once, at the end.

## Approach

1. **Aggregated the supplementary tables.** Applicants can have many rows in the bureau and previous-application tables. I summarized these rows to one row per applicant with counts, sums, means and rates, then left-joined them to the main table on applicant ID. Examples include the number of active loans, total outstanding debt, the number of overdue loans, the previous refusal rate, and the mean ratio of credit granted to credit requested.
2. **Engineered features.** My hypothesis was that affordability ratios would be more informative than raw amounts. Examples are credit-to-income, annuity (monthly payment)-to-income, goods-price-to-credit and income per family member, plus the mean, spread and count of the external credit scores.
3. **Prevented data leakage.** All preprocessing lives inside a scikit-learn `Pipeline` with a `ColumnTransformer`:
   - Numeric columns get median imputation with missing-value indicators, then standard scaling.
   - Categorical columns get a "Missing" fill, then one-hot encoding.
   - XGBoost receives the numeric columns as-is, because it handles missing values natively.

   Because preprocessing is part of each pipeline, imputation and scaling are re-fit on the training folds only, so no information leaks from the validation or test data.
4. **Handled class imbalance.** Every split was stratified. The logistic regression, decision tree and random forest models also used `class_weight='balanced'`. XGBoost was trained without class weighting.
5. **Compared seven models.**
   - Two baselines: always approve, and logistic regression on the three external credit scores only.
   - Logistic regression (unweighted and balanced), a decision tree, a random forest, and XGBoost.
6. **Tuned hyperparameters.** Tuning used stratified 5-fold cross-validation on a 60,000-row stratified sample of the training set: `GridSearchCV` for logistic regression and the trees, and `RandomizedSearchCV` with 40 sampled configurations for XGBoost. When configurations scored about the same, I chose the simpler one. For example, I chose a random forest depth of 8 over 24, which scored about the same but overfit, with a training AUC near 1.0.
7. **Evaluated the models.**
   - Models and feature sets were compared using stratified 5-fold cross-validation on the full training set.
   - Each tuned model was then fit on the full training set and scored once on the held-out test set.
   - Significance was measured with a **paired bootstrap**: the test set was resampled 1,000 times to build a 95% confidence interval for the difference in ROC AUC between two models.

<details>
<summary>Tuned hyperparameters</summary>

| Model | Settings |
|---|---|
| Logistic regression | `C = 0.00208` (equivalent to λ = 0.01), `max_iter = 1000` |
| Decision tree | `max_depth = 10`, `min_samples_leaf = 0.0208` (about 2% of training rows) |
| Random forest | `n_estimators = 200`, `max_depth = 8`, `max_features = 0.1` |
| XGBoost | `n_estimators = 741`, `learning_rate = 0.0171`, `max_depth = 4`, `subsample = 0.646`, `colsample_bytree = 0.99` |

</details>

## Results

### Cross-validation on the training set (mean ROC AUC over 5 folds)

| Model | Application data only | + Engineered & bureau features | + Previous applications |
|---|---|---|---|
| Baseline: always approve | 0.5000 | 0.5000 | 0.5000 |
| Baseline: credit scores only (logistic regression) | 0.7224 | 0.7224 | 0.7224 |
| Logistic regression | 0.7465 | 0.7510 | 0.7573 |
| Logistic regression (balanced) | 0.7475 | 0.7512 | 0.7577 |
| Decision tree (balanced) | 0.7117 | 0.7242 | 0.7243 |
| Random forest (balanced) | 0.7344 | 0.7448 | 0.7485 |
| **XGBoost** | 0.7571 | 0.7654 | **0.7699** |

Standard deviations across folds ranged from 0.001 to 0.004.

### Final held-out test set (61,503 applications, all features)

| Model | Test ROC AUC |
|---|---|
| Baseline: always approve | 0.5000 |
| Baseline: credit scores only (logistic regression) | 0.7239 |
| Logistic regression | 0.7607 |
| Logistic regression (balanced) | 0.7611 |
| Decision tree (balanced) | 0.7261 |
| Random forest (balanced) | 0.7527 |
| **XGBoost** | **0.7724** |

| Paired bootstrap comparison (1,000 resamples) | ROC AUC difference | 95% confidence interval |
|---|---|---|
| XGBoost vs. credit-score baseline | +0.0485 | +0.0444 to +0.0526 |
| XGBoost vs. logistic regression (balanced) | +0.0113 | +0.0087 to +0.0137 |

Neither interval includes zero, so both improvements are statistically significant.

### What drives the predictions

| Rank | Random forest | Importance | XGBoost | Importance |
|---|---|---|---|---|
| 1 | AVG_EXTERNAL_SOURCE | 0.285 | AVG_EXTERNAL_SOURCE | 0.092 |
| 2 | EXT_SOURCE_3 | 0.129 | NAME_EDUCATION_TYPE (higher education) | 0.015 |
| 3 | EXT_SOURCE_2 | 0.111 | CODE_GENDER (male) | 0.012 |
| 4 | EXT_SOURCE_1 | 0.043 | GOODS_TO_CREDIT_RATIO | 0.012 |
| 5 | DAYS_EMPLOYED | 0.029 | PREV_REFUSED_RATE | 0.011 |
| 6 | PREV_GRANTED_TO_REQUESTED_MEAN | 0.028 | EXT_SOURCE_3 | 0.011 |

- In the random forest, the four credit-score features carried about 57% of the total importance. XGBoost spread importance more evenly across features.
- The most important feature in both models, `AVG_EXTERNAL_SOURCE`, was one I engineered. Engineered and supplementary-table features such as `GOODS_TO_CREDIT_RATIO`, `PREV_REFUSED_RATE` and `PREV_GRANTED_TO_REQUESTED_MEAN` also appeared near the top.

## Business impact

- **Better ranking of risk.** ROC AUC is the probability that the model scores a randomly chosen defaulter as riskier than a randomly chosen repayer. On the test set, the credit-score baseline put about 27.6% of those pairs in the wrong order, and XGBoost 22.8%: **17.6% fewer mis-ranked pairs**. In the Gini coefficient commonly used in credit scoring (2 × AUC − 1), that is an increase from 0.448 to 0.545. Better ranking generally lets a lender approve the same number of applicants with fewer defaults, or approve more applicants at the same level of risk.
- **The approval cutoff is a business decision, not just a modeling one.** The two logistic regression models below had nearly the same ROC AUC (about 0.747), yet behaved very differently at the default 0.5 cutoff. These counts are pooled over the 5 cross-validation folds, using the application data only.

  | Logistic regression | Defaulters correctly flagged | Repaying applicants wrongly declined |
  |---|---|---|
  | Unweighted | 129 of 19,860 (0.6%) | 128 of 226,148 (0.1%) |
  | Balanced class weights | 13,512 of 19,860 (68%) | 71,229 of 226,148 (31.5%) |

  Where to set the cutoff depends on the cost of a default compared with the profit lost by declining a customer who would have repaid.
- **Supplement credit scores, don't replace them.** The credit scores remain the strongest predictors, so the practical recommendation is to keep using them where available and layer the additional data on top.

## Limitations and next steps

- **Put a dollar value on the improvement.** This needs the average loss per default and the average profit per repaid loan, which are not in the Kaggle data.
- **Evaluate on thin-file applicants.** Score the model separately on applicants with missing credit scores or no bureau history, where the additional data should matter most.
- **Add the remaining tables.** Four supplementary tables were not used: `installments_payments`, `credit_card_balance`, `POS_CASH_balance` and `bureau_balance`.
- **Review fairness.** Gender appeared among XGBoost's most important features. Many jurisdictions restrict the use of protected attributes in credit decisions, so a production model would need a fairness review and would likely drop such features.

## How to run

**1. Install the dependencies**

```bash
pip install -r requirements.txt
```

**2. Download the data.** The data is not included in this repository. Accept the competition rules on [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data), download the data, and place `application_train.csv`, `bureau.csv` and `previous_application.csv` in a folder named `home-credit-default-risk/` next to `home_credit_script.py`.

**3. Choose a run step.** The run flags are at the top of `home_credit_script.py`. Set the flag for each step you want to run to `True` and the others to `False`, then run the script. To reproduce the "+ Engineered & bureau features" column, also uncomment `Engr_And_Bureau_Feats` in the `feature_sets` list.

| Flag | What it does |
|---|---|
| `RUN_HYPERPARAMETER_TUNING` | Tunes each model with 5-fold CV on a 60,000-row sample, prints the best settings and saves `grid_search_results_<model>.csv`. The tuned values are already entered in the `algorithms_to_run` dictionary. |
| `RUN_TRAINING_SET_CV` | Runs 5-fold CV on the full training set for each feature set. Prints the mean and standard deviation of ROC AUC per model, confusion matrices and feature importances. |
| `RUN_FINAL_TEST` | Fits each model on the full training set, scores the held-out test set once, and runs the bootstrap comparisons. The models being compared are set by the `proposed` and `baseline` variables in the final test section. |

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost

## Acknowledgments

- Data: Home Credit Group, via the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) competition.
- AI assistance: Claude (Anthropic) was used for code review, concept explanations and debugging, as disclosed in the course report. Data preparation, feature engineering, model selection, experiments and interpretation are my own work.
