from scipy.stats import loguniform, uniform, randint
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.utils import resample

###########################################################################
# CIS 581: Machine Learning - Final Project
# Home Credit Default Risk Classification
# Name: Todd Sekmistrz
##########################################################################

# Options show pandas shows all columns
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

APPLICATION_DATA_FILE = 'home-credit-default-risk/application_train.csv'
CREDIT_BUREAU_FILE = 'home-credit-default-risk/bureau.csv'
PREV_APPLICATION_FILE = 'home-credit-default-risk/previous_application.csv'

######### Run Settings ########
RUN_HYPERPARAMETER_TUNING = False        # Step 1: Smaller 60,000 sample size of training set. 5-fold cross validation
RUN_TRAINING_SET_CV = True            # Step 2: Compare models with final hyperparameters on the Full training set (5-fold CV)
RUN_FINAL_TEST = True                 # Step 3: Train on full train set. Then score on the final test set.

# Descriptions of the dataset columns
#DESCRIPTION_FILE = 'HomeCredit_columns_description.csv'
#column_descriptions = pd.read_csv(DESCRIPTION_FILE, index_col=0)
#print(column_descriptions[column_descriptions['Table']])


# Split the application_train.csv into a training set and testset
# Note: The "application_test.csv" provided by Kaggle does not include the final target value because it was originally
# a competition. Using the application_train.csv as the full dataset, which is then split into train and test
# sets.

# Step 1: Load and split data (put 20% of data aside for final testing set)
def load_data(testsize=0.2):
    # SK_ID_Curr (i.e. the ID for each applicant) is used as the index so it stays with the rows for identification.
    dataset = pd.read_csv(APPLICATION_DATA_FILE, index_col="SK_ID_CURR")

    # Stratified data split --> The number of people who default on their loan is likely a small percentage (i.e., most
    # people repay their loan). Therefore stratifying the dataset based on the "TARGET" column so there are equal proportions
    # of loan default examples in both the training set and testset.
    trainset, testset = train_test_split(dataset,test_size=testsize,stratify=dataset["TARGET"], random_state=42)
    return dataset, trainset, testset


def simple_placeholder_fixes(df):
    df = df.copy()            # Make a copy of the dataframe instead of modifying the original
    # The Days Employed feature (column) has a placeholder value of "365,243" for retirees. All other days
    # records have a negative value indicate days of employment before application date. --> Therefore I replaced
    # "365,243" with NaN "Not a Number".

    # Flag column. If 365243 anomaly then mark 1 value in column.
    df['DAYS_EMPLOYED_ANOMALY'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
    # Replace 365243 with Not a Number (NaN) --> Missing number in pandas
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)

    return df

######################################################################################################
# Load functions: Each load function aggregates multiple rows per applicant in the supplemental .csv files into a
# single row per applicant ID (i.e. SK_ID_CURR).

def load_bureau_data(path=CREDIT_BUREAU_FILE):
    # The credit bureau file is a separate csv provided with the competition dataset.
    bureau_df = pd.read_csv(path)

    bureau_df['IS_ACTIVE'] = (bureau_df['CREDIT_ACTIVE'] == 'Active').astype(int)  # Flag each row 0/1 for active credit
    bureau_df['IS_OVERDUE'] = (bureau_df['AMT_CREDIT_MAX_OVERDUE'] > 0).astype(int) # 0/1 flags any overdue

    # Create a filter to find total (sum) of active credit granted and debt (loans remaining)
    # 'ACTIVE_CREDIT_AMT' and "ACTIVE_DEBT"AMT" only include active loans. Any loan that is not active is not included replaced 0.
    bureau_df['ACTIVE_CREDIT_AMT'] = bureau_df['AMT_CREDIT_SUM'].where(bureau_df['IS_ACTIVE'] == 1, 0)      # Credit amount
    bureau_df['ACTIVE_DEBT_AMT'] = bureau_df['AMT_CREDIT_SUM_DEBT'].where(bureau_df['IS_ACTIVE'] == 1, 0)   # Actual open loan amount

    # The same applicant ID can have multiple previous loan histories with the outside credit bureau. Therefore the
    # bureau metrics have to be aggregated / combined for each applicant ID. For example, an applicant ID could have
    # three previous loans in the credit bureau report. Need to group those multiple credit histories per the current ID#.

    temp_bureau_grouped_ID = bureau_df.groupby('SK_ID_CURR')   # Group multiple bureau records by applicant ID #
    # temp_grouped_bureau_data is only used temporarily to retrieve a count / sum of the various columns (below)

    bureau_aggregated = pd.DataFrame({
        'HIST_LOAN_COUNT_BUREAU' : temp_bureau_grouped_ID['SK_ID_CURR'].count(),
        'ACTIVE_LOAN_COUNT_BUREAU' : temp_bureau_grouped_ID['IS_ACTIVE'].sum(),   # Sum used to count 1's (otherwise counts 0 flags)
        'OVERDUE_COUNT_BUREAU' : temp_bureau_grouped_ID['IS_OVERDUE'].sum(),
        'ACTIVE_CREDIT_SUM' : temp_bureau_grouped_ID['ACTIVE_CREDIT_AMT'].sum(),  # Credit -> How much was originally loaned (loan still active)
        'ACTIVE_OUTSTANDING_DEBT' : temp_bureau_grouped_ID['ACTIVE_DEBT_AMT'].sum(), # Debt -> Amount value remaining on loan
    })

    return bureau_aggregated    # Only contains aggregated bureau data, still needs to be joined to main test dataframe


def load_prev_application_info(path=PREV_APPLICATION_FILE):
    # The PREV_APPLICATION_FILE holds data about previous applications by the same person (SK_ID_CURR). There
    # are multiple previous applications by the same ID in some situations, therefore need to be aggregated.
    df_temp = pd.read_csv(path)     # Read in CSV
    df_prev_app = df_temp.copy()    # Make a copy of the dataframe to modify

    # print(df_prev_app.head(20))

    # Fix the days employed anomaly in the previous application data. This is the same as the simple_placeholder_fixes()
    # List of columns that measure days since ____ use 365,243 as placeholder (all other values negative). Replace
    # 365243 with not a number (nan). Otherwise 365,243 will skew averages / calculations.
    columns_w_days = ['DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE', 'DAYS_LAST_DUE_1ST_VERSION',
                      'DAYS_LAST_DUE', 'DAYS_TERMINATION']
    df_prev_app[columns_w_days] = df_prev_app[columns_w_days].replace(365243, np.nan)

    # Add flag variable columns (used for counts)
    df_prev_app['WAS_APPROVED'] = (df_prev_app['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)   # 0/1 flag
    df_prev_app['WAS_DENIED'] = (df_prev_app['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)
    df_prev_app['WAS_LAST_YEAR'] = (df_prev_app['DAYS_DECISION'] >= -365).astype(int)   # Last decision within 365 days

    # Ratio of amount requested (applied for) versus credit given
    df_prev_app['CREDIT_GRANTED_TO_REQUESTED'] = (df_prev_app['AMT_CREDIT'] / df_prev_app['AMT_APPLICATION']).replace([np.inf, -np.inf], np.nan)

    # Aggregate the multiple loan records per user ID. Columns of previous_application.csv have the same names as
    # application_test.csv --> Added PREV_... to prevent ovewriting / confusing which is which
    # Tried Pandas "Named Aggregations" using aggregate() function instead of dataframe operations (used previously in
    # load_bureau_data()). PANDAS NAMED AGGREGATION DOCUMENTATION website.
    # New column name = (Column to Aggregate, math operation)

    prev_apps_grouped_ID = df_prev_app.groupby('SK_ID_CURR').aggregate(
        PREV_APP_COUNT = ('SK_ID_PREV', 'count'),
        PREV_APPROVED_COUNT = ('WAS_APPROVED', 'sum'),
        PREV_REFUSED_COUNT = ('WAS_DENIED', 'sum'),
        PREV_REFUSED_RATE = ('WAS_DENIED', 'mean'),
        PREV_LAST_YEAR_APP_COUNT = ('WAS_LAST_YEAR', 'sum'),
        PREV_MOST_RECENT_DECISION = ('DAYS_DECISION', 'max'),   # Closer date is smaller negative value (max value)
        PREV_AMT_CREDIT_MEAN = ('AMT_CREDIT', 'mean'),
        PREV_AMT_ANNUITY_MEAN = ('AMT_ANNUITY', 'mean'),        # Previous avg monthly payment (out) on prev loans
        PREV_GRANTED_TO_REQUESTED_MEAN = ('CREDIT_GRANTED_TO_REQUESTED', 'mean'),
        PREV_LOAN_TERM_MEAN = ('CNT_PAYMENT', 'mean'),  #CNT_Payment is term of previous credit application
    )
    return prev_apps_grouped_ID

# def load_installments_data() --> Skipped for now. Add later if time.



def add_table_features(X_dataframe, aggregated_data, flag_column, count_columns):
    # Used to add aggregated data from other .csv files to the main application_test.csv dataframe
    rows_before_join = len(X_dataframe)         # Double check -> Records number of rows in dataset before merge

    # Add the aggregated features from each supplemental table to main dataframe via a left join() that uses the
    # SKI_ID_CURR index. Both indexed on SK_ID_CURR which is applicant ID#
    X_dataframe = X_dataframe.join(aggregated_data, how='left', validate='one_to_one')

    # Assert used as a double check. This creates an error is the number of rows don't match.
    assert len(X_dataframe) == rows_before_join

    # Flag column to indicate index from one of the supplementary tables matches index of the main table
    # The cleaning steps fill missing values with the median, so the flag provides a way to tell if the value was
    # orginally missing. This makes the no history explicit after data cleaning fills in missing values.
    X_dataframe[flag_column] = X_dataframe.index.isin(aggregated_data.index).astype(int)

    # No record in the count or sum columns means no history. Fill the values with zeros instead of the imputer later
    # filling it in with the median values. Rate and average columns left as NaN (not replaced with 0).
    X_dataframe[count_columns] = X_dataframe[count_columns].fillna(0)

    return X_dataframe


def add_original_engineered_features(dataframe):
    # Engineered features created from the original application_test.csv file
    df = dataframe.copy()          # Make changes to a copy

    # Custom Features
    # Note to self: Annuity in this context means reoccuring loan payment (out), not a retirement income in.
    df['CREDIT_TO_INCOME_RATIO']= df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_TO_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']  # i.e. Loan burden (debt / income)
    df['CREDIT_TO_ANNUITY'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']   # Total credit / reoccuring payment ~ Term length
    df['GOODS_TO_CREDIT_RATIO'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']      # How much of the goods price is via loan
    df['INCOME_PER_PERSON_RATIO'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    df['AGE_TO_EMPLOYMENT_LENGTH_RATIO'] = df['DAYS_BIRTH'] / df['DAYS_EMPLOYED']

    external_sources = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']]
    df['AVG_EXTERNAL_SOURCE'] = external_sources.mean(axis=1)    # Mean of each row for External Sources
    df['STD_EXTERNAL_SOURCE'] = external_sources.std(axis=1)     # Standard deviation between external sources
    df['EXTERNAL_SOURCE_COUNT'] = external_sources.notna().sum(axis=1)   # Counts external sources reported for each applicant (row).

    df = df.replace([-np.inf, np.inf], np.nan)  # Divide by zero check. Any value approaching infinity changed to NaN before returning

    return df

def make_preprocessor(for_xgboost=False):
    # Replaced clean_data() function (now commented out at the bottom of the file). clean_data() was fit on all the
    # X_train data before the cross-validation folds were made, which led to data leakage via the median and scaling
    # values into the validation set. Each model (learner) is now put into a Pipeline along with the cleaning steps, so
    # the cleaning is fit on the training folds only. The Pipeline also allows easy use of the GridSearchCV for
    # hyperparamter tuning. Based on examples in "Hands-On Machine Learning with Scikit-Learn" by Aurelien Geron
    # (p.83-91). Column_Transformer() and Pipeline() functions automate the data cleaning steps into a repeatable process.

    # Numerical Columns: Fill the missing values then median, then scale using standard scaler
    if for_xgboost == False:
        numerical_pipeline = Pipeline([
            # # Fill missing numerical values with median. Also adds 0/1 flag if value was originally missing
            ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
            ('standardize', StandardScaler())])             # Makes sure all feature values are on a similar scale
    else:
        numerical_pipeline = 'passthrough'                        # XGboost handles missing values and does not need scaling

    # Categorical text columns --> Fill missing values with "Missing" and then One Hot Encode
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),  # Replace missing values with "Missing"
         ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))   #One-Hot Encode categorical values
    ])

    # Column Transformer calls the numerical_pipeline & categorical_pipeline depending on datatype of the column.
    # The datatype of the column is determined automatically by the make_column_selector() function
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, make_column_selector(dtype_include=np.number)),
        ('cat', categorical_pipeline, make_column_selector(dtype_exclude=np.number))
    ])

    return preprocessor


# The run_models() function was primarily used in Step 2 for the full training set 5-fold cross validation run.
def run_models(X_train, y_train, algorithms_to_run, splits, show_importances=False):
    # X_train is the dataframe *before* cleaning. Each learner is a Pipeline containing both the cleaning steps & the
    # model, so the cleaning step is fit on the training folds only when learner_copy.fit() is called inside the fold
    # loop (below). show_importances flag allows toggling on and off the feature importances. Default is False (off) because slow.
    mean_results = {}
    fold_aucs = {}      # Record ROC AUC for every fold for every learner. Used later for statistical significance test

    for name, learner in algorithms_to_run.items():
        fold_results = []                               # List temporarily stores results for the folds per each learner
        cumulative_conf_mtrx = np.zeros((2,2), dtype=int)       # Initialize an empty confusion matrix for running total

        print("")
        print('Running learner = ' + name)

        for fold, (train_indexes, val_indexes) in enumerate(splits, start=1):

            X_train_folds = X_train.iloc[train_indexes]     # Dataframes so use iloc to get index
            y_train_folds = y_train.iloc[train_indexes]
            X_val_folds = X_train.iloc[val_indexes]
            y_val_folds =   y_train.iloc[val_indexes]


            # OLD: Used for clean_data() implementation
            # Clean the data inside each fold. clean_data() learns medians from the training folds only, then applies
            # it to the validation fold (to prevent data leakage) during validation phase.
            #X_train_folds, X_val_folds, feature_names = clean_data(X_train_folds, X_val_folds)

            # Make a fresh copy of the model / learner for each fold with scikit clone()
            learner_copy = clone(learner)

            # Fit the model / learn the weights (and cleaning steps)
            learner_copy.fit(X_train_folds, y_train_folds)

            # Make predictions on the tune (validation) set
            val_predictions = learner_copy.predict(X_val_folds)    #Binary 0/1 class predictions. 50% threshold
            val_prob_scores = learner_copy.predict_proba(X_val_folds)[:, 1] # Probability of default instead of 0/1 classification
            # Copies all rows, and only predicted prob default (column 1)

            # Determine performance on the validation (tune) set
            conf_mtrx = confusion_matrix(y_val_folds, val_predictions, labels=[0,1])       # Make a confusion matrix
            true_neg, false_pos, false_neg, true_pos = conf_mtrx.ravel()     # Flatten confusion matrix & assign metrics

            cumulative_conf_mtrx = cumulative_conf_mtrx + conf_mtrx     # Add fold matrix to running total for learner

            fold_results.append({
                "Fold": fold,
                "Accuracy": accuracy_score(y_val_folds, val_predictions),
                "ROC AUC": roc_auc_score(y_val_folds, val_prob_scores),
                "TN": true_neg,
                "FP": false_pos,
                "FN": false_neg,
                "TP": true_pos,
                "FP Rate": false_pos / (false_pos + true_neg),  # Percent good applicants marked as high risk (denied credit)
                "FN Rate": false_neg / (false_neg + true_pos)   # Precent risky applicants provided credit (missed by model)
            })

        # Turn list into a dataframe -> Table output display for all folds
        results = pd.DataFrame(fold_results).set_index('Fold')

        summary_table = results.astype(float)              # Copy as a second table and cast to decimal for avg calc
        summary_table.loc["Mean"] = results.mean()  # Add row for the average / mean across folds
        summary_table.loc["Std"] = results.std()    # Record standard deviation across folds

        # Cumulative counts across all folds in the confusion matrix
        columns_to_count = ["TN", "FP", "FN", "TP"]
        summary_table[columns_to_count] = summary_table[columns_to_count].round().astype(int)

        # Print Fold & Average (Mean) Results
        print(summary_table.round(4))
        print("")

        # Print the cumulative confusion matrix for the learner / model (all folds)
        print(pd.DataFrame(cumulative_conf_mtrx,
                           index=["Actual: Repaid Loan (0)", "Actual: Loan Default (1)"],
                           columns=["Predicted: Would Repay (0)", "Predicted: Loan Default (1)"]))

        mean_results[name] = summary_table.loc["Mean"]  # Save each learner's averages for comparison
        fold_aucs[name] = results["ROC AUC"]        # Save each learner's fold scores for significance test


        # Feature Importance / Selection using results from Random Forest & XGBoost classifiers
        # Only show feature importance if toggle is switched on. Each learner is a Pipeline, so
        # learner.named_steps['model'] is the model inside the pipeline.
        if show_importances == True and isinstance(learner.named_steps['model'], (RandomForestClassifier, xgb.XGBClassifier)):
            feature_names = learner_copy.named_steps['prep'].get_feature_names_out()
            importances = pd.Series(learner_copy.named_steps['model'].feature_importances_,
                                    index=feature_names).sort_values(ascending=False)
            print("Top 20 most important features: ")
            #print(importances.head(20).round(3))          # Long feature names -> Not easy to print for report
            print(importances.head(20).rename(lambda name: name[5:35]).round(3))    # Shortens feature name for printing
            print("")

    # Transpose so model names are on row labels and columns are metrics.
    return pd.DataFrame(mean_results).T, pd.DataFrame(fold_aucs)


def bootstrap_auc_difference(y_true, scores_a, scores_b, n_iterations=1000):
    # Note: Used Practical Statistics for Data Scientists by Peter Bruce and Introduction to Machine Learning in Python
    # Pollard T., Peru G. (2022). Introduction to Machine Learning in Python (Carpentries Incubator). Version [0.1.0].
    # for the bootstrapping structure and guidance.

    differences = []
    for i in range(n_iterations):
        # resample() picks the same random rows from all three arrays, so they stay lined up
        # uses random_state=i to pick new values for each iteration. random_state=42 would produce the same values for
        # each resample. Not including a random_state (i.e. None) could not be reproduced.

        y_bs, scores_a_bs, scores_b_bs = resample(y_true, scores_a, scores_b, replace=True, random_state=i)
        auc_a = roc_auc_score(y_bs, scores_a_bs)
        auc_b = roc_auc_score(y_bs, scores_b_bs)

        differences.append(auc_a - auc_b)   # Same rows in both models. Paired difference.

        # Note to Self: Used to measure the spread of the confidence interval using 1,000 hypothetical (bootstrapped) datasets.

    # Note: observed_diff is the actual difference on the actual testset (without bootstrapping)
    # The two numbers go together. The observed difference +/- the confidence interval from the bootstrap loop.
    observed_diff = roc_auc_score(y_true, scores_a) - roc_auc_score(y_true, scores_b)
    ci_low, ci_high = np.percentile(differences, [2.5, 97.5])    #95% confidence

    #print("Bootstrap check:", len(differences), "differences, standard deviation =", round(np.std(differences), 4))

    return observed_diff, ci_low, ci_high



if __name__ == "__main__":
    ###### Step 1: Call the load_data() returns the initial train / test split (along with original dataframe) #####
    df, trainset, testset = load_data()

    # Explore the dataset shape and columns
    print("Full dataset shape:", df.shape)
    #print(df.head(15))
    #df.info(verbose=True, show_counts=True)

    # Confirm stratification --> Ratios of loan default to repayment should be similar across splits
    # print("Original dataset: ", df["TARGET"].mean())
    # print("Training Set: ", trainset["TARGET"].mean())
    # print("Test Set: ", testset["TARGET"].mean())

    # Separate features (X) from the target label (y)
    X_train = trainset.drop(columns=['TARGET'])
    y_train = trainset['TARGET']
    X_test = testset.drop(columns= ['TARGET'])
    y_test = testset['TARGET']

    ##### Step 2: Initial Data Prep & Load Supplemental Data Tables #######
    #  Note: Aggregation of rows (needed for feature engineering) happens in the load() function calls

    # Call simple_placeholder_fixes() on both train and test sets
    X_train = simple_placeholder_fixes(X_train)
    X_test = simple_placeholder_fixes(X_test)

    # Aggregate and pull in the data from the separate credit bureau report (bureau.csv)
    bureau_aggregated_data = load_bureau_data(CREDIT_BUREAU_FILE)

    # Aggregate and pull in the data from the previous applications file (previous_applications.csv)
    prev_app_aggregated_data = load_prev_application_info(PREV_APPLICATION_FILE)

    # Count and sum columns that are filled with 0 when an applicant has no record in the table
    bureau_count_columns = ['HIST_LOAN_COUNT_BUREAU', 'ACTIVE_LOAN_COUNT_BUREAU', 'OVERDUE_COUNT_BUREAU',
                            'ACTIVE_CREDIT_SUM', 'ACTIVE_OUTSTANDING_DEBT']

    prev_app_count_columns = ['PREV_APP_COUNT', 'PREV_APPROVED_COUNT', 'PREV_REFUSED_COUNT', 'PREV_LAST_YEAR_APP_COUNT']

    # I wanted to compare performance across different sets of features. For example, original features (no engineering),
    # manually added / engineered features, features from the outside credit bureau (bureau.csv), and a combination of
    # original features + engineered features + bureau features. Created a dictionary containing each feature "set"
    # for comparison.

    feature_sets = [
        # (Set Name | Engineered Features | Bureau Features | Previous Application Features
        ("Original", False, False, False),
        #("Engineered_Features", True, False, False),
        #("Bureau_Features", False, True, False),
        #("Engr_And_Bureau_Feats", True, True, False),
        ("Engr_Bureau_And_PrevApp_Feats", True, True, True)
    ]

    ########## Step 3: Prepare Models ###############################################
    # Each learner is a Pipeline that includes cleaning steps and the model. The same Pipeline is used for the
    # cross validation, the hyperparameter tuning (using GridSearchCV), and later in the final test.
    algorithms_to_run = {

        ################## Baseline Algorithms ####################
        # Baseline 1: Approve Every Loan (same as always predicting that the loan will be repaid)
        "Baseline_AlwaysApprove": Pipeline([('prep', make_preprocessor()), ('model', DummyClassifier(strategy='prior'))]),

        # Baseline 2: Simple Baseline that performs logistic regression using only the three external credit scores.
        # From a business perspective, this shows if its worth spending the time and effort to build a more complex model.
        "Baseline_ExtSources_LogReg_Bal": Pipeline([
            # Select only the three (3) external credit scores
            ('select', ColumnTransformer([('ext', 'passthrough', ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3'])])),
            # Imputer fills missing values with median. The add_indicator adds a 0/1 flag if the value was originally missing.
            ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
            ('scale', StandardScaler()),        # Logistic regression works best on similar scaled feature values
            ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
        ]),

        ########### Tuned Algorithms #################################################
        # Note: Algorithms have already been tuned / updated with optimal hyperparameters based on GridSearch and
        # RandomizedSearchCV (see Step 6 below). The tuning in Step 6 can be rerun if necessary
        # with RUN_HYPERPARAMETER_TUNING = True to show the effect of various hyperparameters selected with GridSearch
        # and RandomizedSearchCV on ROC AUC performance.

        # Both logistic regression learners use max_iter=1000 so class weight (balance) is the only difference
        "LogisticRegression" : Pipeline([('prep', make_preprocessor()),
                                         ('model', LogisticRegression(C=0.002083333333, max_iter=1000, random_state=42))]),

        "LogisticRegression_Balanced": Pipeline([('prep', make_preprocessor()),
                                                 ('model', LogisticRegression(C=0.002083333333, max_iter=1000,
                                                                              class_weight='balanced',random_state=42))]),

        "DecisionTree_Balanced": Pipeline([('prep', make_preprocessor()),
                                                   ('model', DecisionTreeClassifier(max_depth=10, class_weight='balanced',
                                                                                    min_samples_leaf=0.0208333333, # Fraction is multiplied x num samples
                                                                                    random_state=42))]),

        # Depth 8 score was within 0.001 of depth 24 and had much less overfitting
        "RandomForest_Balanced": Pipeline([('prep', make_preprocessor()),
                                           ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                                                  max_features=0.1, max_depth=8, n_jobs=-1, random_state=42))]),


        # Tied top result score (0.7636) but roughly half the number of trees and lower train/validation gap (i.e. overfitting)
        "XGBoost": Pipeline([('prep', make_preprocessor(for_xgboost=True)), # Turn on feature importance
                             ('model', xgb.XGBClassifier(n_estimators=741, learning_rate=0.017082, max_depth=4,
                                                         n_jobs=-1, subsample=0.646, colsample_bytree=0.99,
                                                         random_state=42))]),

    }

    # K-fold Cross Validation (Stratified) Setup
    # Used stratified b/c unbalanced dataset. Makes sure enough loan defaults per fold.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Folds are only created once. Each feature set is run on the same folds for comparison purposes
    splits = list(skf.split(X_train, y_train))

    all_results = {}        # Table for the means
    all_fold_aucs = {}      # Fold scores for each feature set for significance tests later

    for set_name, use_engineered_feats, use_bureau_info, use_prev_app_info in feature_sets:
        print("")
        print(f"----- Feature Set: {set_name} ------------- ")

        # Start with the original baseline dataset (no added features).
        # Used temp variables to prevent the X_train and X_test variables from being overwritten by the returned
        # dataframe after the function runs. X_train and X_test continue pointing at the original dataframe
        X_train_temp = X_train
        X_test_temp = X_test

        if use_engineered_feats == True:
            X_train_temp = add_original_engineered_features(X_train_temp)
            X_test_temp = add_original_engineered_features(X_test_temp)

        if use_bureau_info == True:
            X_train_temp = add_table_features(X_train_temp, bureau_aggregated_data,'HAS_BUREAU_RECORD', bureau_count_columns)
            X_test_temp = add_table_features(X_test_temp, bureau_aggregated_data, 'HAS_BUREAU_RECORD', bureau_count_columns)

        if use_prev_app_info == True:
            X_train_temp = add_table_features(X_train_temp, prev_app_aggregated_data, 'HAS_PREV_APP_RECORD', prev_app_count_columns )
            X_test_temp = add_table_features(X_test_temp, prev_app_aggregated_data, 'HAS_PREV_APP_RECORD', prev_app_count_columns)


        ##### Step 4: Call the clean_data() method ####
        # Cleaning is no longer a separate step --> Combined in the learner Pipeline.

        #OLD: X_train_prepared, X_test_prepared, feature_names = clean_data(X_train_temp, X_test_temp)


        ########## Step 5: Run and Evaluate the models on the full training set #############
        if RUN_TRAINING_SET_CV == True:
            all_results[set_name], all_fold_aucs[set_name] = run_models(X_train_temp, y_train, algorithms_to_run, splits, show_importances=True)


    if RUN_TRAINING_SET_CV == True:
        roc_auc_by_set = {}   # Mean / Average ROC AUC per learner.  Dictionary (not list). Need keyword accessible
        roc_auc_std_by_set = {}     # Second dictionary to hold standard deviation per fold
        for set_name, results in all_results.items():
            roc_auc_by_set[set_name] = results["ROC AUC"]
            roc_auc_std_by_set[set_name] = all_fold_aucs[set_name].std()

        #### Print the final comparisons on the test / validation sets
        print("")
        print('Mean ROC AUC across folds:')
        print(pd.DataFrame(roc_auc_by_set).round(4))

        print("")
        print("Standard Deviation of ROC AUC across folds:")
        print(pd.DataFrame(roc_auc_std_by_set).round(4))


    ################### Step 4: Hyperparameter tuning using scikit-learn GridSearchCV #######################
    # Note: The Hyperparameter tuning section below is usually run before the RUN_TRAINING_SET() above.

    # GridSearchCV tries each combination of parameters listed, scores each one with Kfold cross validation

    if RUN_HYPERPARAMETER_TUNING == True:
        tuning_folds = 5        # Number of folds used by GridSearch

        # Use a smaller sample size of 60,000 for hyperparameter tuning. Still uses stratify because of the unbalanced dataset.
        X_tune, _, y_tune, _ = train_test_split(X_train_temp, y_train, train_size=60_000, stratify=y_train, random_state=42)


        print(f"\n---- Tuning on feature set: {set_name} ({X_tune.shape[0]:,} rows and {X_tune.shape[1]:,} columns) ----")

        # Alphas for Logistic Regression Regularization
        # Scikit-Learn LogisticRegression() uses the variable C for regularization term, which is the inverse of
        # lambda that we learned about in class. C = 1 / (lamba x number of training rows)
        llambda = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
        leaf_sizes = [10, 50, 200, 500, 1000]       # 10 samples per leaf probably overfits. Too few samples per leaf
        tuning_train_rows = len(X_tune) * (tuning_folds - 1) // tuning_folds
        # Reports best performing leaf size as a fraction (percent) of the X_tune size instead of a hardcoded number.
        # This way the fraction can be used for the final model parameter instead of a value which would be too small
        # for the larger dataset.  Leaf sizes in grid  above were picked based on ~60k X_tune sample size for Cross Validation.
        # But actual test run will be larger, therefore I converted to a fraction / percentage of total sample size,
        # not a hardcoded number for leaf size for later changes to the sample size.


        # A dictionary of multiple parameter grids (also dictionaries)
        param_grids = {

            "Baseline_AlwaysApprove": {},       # Empty paramater grids so baselines can run at same time as tuning
            "Baseline_ExtSources_LogReg_Bal": {},   # for comparison purposes.

            "LogisticRegression": {
                'model__C': [1 / (lam * tuning_train_rows) for lam in llambda]},
                # Note to Self: This one is NOT balanced to show the difference between balanced and unbalanced.

            "LogisticRegression_Balanced": {
                'model__C': [1 / (lam * tuning_train_rows) for lam in llambda]},
                # C = 1 / (alpha x number of training rows). Scikit-Learn LogisticRegression uses C instead of alpha.
                # The scikit-learn LogisticRegression() learner optimizes the step size automatically, so no need
                # for grid search on step size.

            "DecisionTree_Balanced": {
                'model__max_depth': [3, 5, 10, 15],    # Deeper trees are more complex --> Possible overfitting. Depth 3 probably underfits
                'model__min_samples_leaf': [size / tuning_train_rows for size in leaf_sizes]},
                # Small number of samples per leaf can lead to / be result of overfitting. Requiring too many samples
                # per leaf limits how finely the tree can classify applicants (underfit).

            "RandomForest_Balanced": {
                # n_estimators -> Number of trees built. Most of the gains found in first 100 trees (cited article).
                'model__max_depth': [8, 12, 16, 24],    # How complex (deep) is each tree.
                # Note to Self: Random Forests can have deeper trees. While the individual trees will overfit, the
                # results are averaged across many trees, which mitigates most of the problem.
                'model__max_features': ['sqrt', 0.1, 0.2]}, # Determines how diverse / random is each tree.
                # The model_max_features is how many features each branch split considers. The default is the squareroot of the
                # total number of features. I also tried 10% and 20% to for hyperparameter tuning to see if it would
                # make any difference.

            "XGBoost": {
                'model__max_depth': randint(3,10), #XGBoost builds trees based on gradient (error) of previous trees
                # Therefore many shallow trees usually works better.
                'model__learning_rate': loguniform(0.005, 0.5),       # Smaller learning rate -> More iterations (trees / estimators) needed
                # Machine Learning with Python by Sebastian Raschka reccomended loguniform() so equally likely to select
                # value. Ex. Equal number of selections between 0.1 to 1.0 (10x) as 100 to 1,000 (10x).
                'model__n_estimators': randint(100, 1500),     # Number of trees created iteratively
                'model__subsample': uniform(0.4, 0.6),         # Percent of rows that each tree sees (start, width) not min/max
                'model__colsample_bytree': uniform(0.4, 0.6),        # Percent of columns (features) that each tree uses
                # uniform() is (starting location, distribution width) not min and max.
            }
        }

        for name, param_grid in param_grids.items():
            print("")
            print(f'Tuning Learner = {name}')

            if name == "XGBoost":
                # Too many possible hyperparameters to exhaustively try with GridSearch. I used RandomizedSearchCV
                # instead to select 40 random hyperparameter configurations to try. 40 param combos x 5 folds = 200 fits
                search = RandomizedSearchCV(algorithms_to_run[name], param_grid, scoring='roc_auc', n_iter=40,
                                            cv=tuning_folds, return_train_score=True, random_state=42)

            else:
                # Use GridSearch for all models other than XGBoost because small search space
                search = GridSearchCV(algorithms_to_run[name], param_grid, scoring='roc_auc', cv=tuning_folds,
                                           return_train_score=True )

            search.fit(X_tune, y_tune)

            print("Best parameters: ", search.best_params_)
            print("Best CV ROC AUC: ", round(search.best_score_,4))

            if 'model__C' in search.best_params_:
                best_lam = 1 / (search.best_params_['model__C'] * tuning_train_rows)
                print(f"Best lambda = {best_lam:g}")

            # Every combination tried. If Train AUC is much higher than Tune / Validation AUC, then likely overfitting.
            tuning_results = pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
            columns_to_show = ['param_' + setting for setting in param_grid] + ['mean_test_score', 'mean_train_score']
            print(tuning_results[columns_to_show].head(10))
            tuning_results.to_csv('grid_search_results_' + name + '.csv', index=False)

################################ Step 6 - FINAL TEST RUN #################################################

    if RUN_FINAL_TEST == True:
        print("")
        print(" ----- FINAL TEST RESULTS ------")
        test_scores = {}

        print(f"\n---- Final test on feature set: {set_name} ({X_test_temp.shape[0]:,} rows and {X_test_temp.shape[1]:,} columns) ----")

        for name, learner in algorithms_to_run.items():
            final_model = clone(learner)
            final_model.fit(X_train_temp, y_train)      # Fit on the full Training set
            # Note: Need predict_proba() below to get probability % of default. Regular predict() would only return
            # binary 0/1 prediction but need probablity for ROC AUC curve
            test_scores[name] = final_model.predict_proba(X_test_temp)[:,1]
            print(f"{name}: Test ROC AUC = {roc_auc_score(y_test, test_scores[name]):.4f}")

        # Bootstrap Comparison:
        # Only compares the best preforming (proposed) model again the baseline. Enter the proposed model name
        # before running
        proposed = "XGBoost"        # Choose best performing model based on 5-fold Cross Validation of full
                                    # Training Set (RUN_TRAINING_SET_CV = True Flag) in Step #2
        baseline = "Baseline_ExtSources_LogReg_Bal"

        # Compare the two models using bootstrap sampling and calculate ROC AUC score difference
        difference, ci_low, ci_high = bootstrap_auc_difference(y_test, test_scores[proposed], test_scores[baseline])

        print("")
        print(f"{proposed} verus {baseline}: AUC Difference = {difference:+.4f}, 95% CI ({ci_low:+.4f}, {ci_high:+.4f})")

        # Second Bootstrap Comparison
        # XGBoost vs. Logistic Regression Balanced (Using all features)
        proposed = "XGBoost"        # Choose best performing model based on 5-fold Cross Validation of full
                                    # Training Set (RUN_TRAINING_SET_CV = True Flag) in Step #2
        baseline = "LogisticRegression_Balanced"

        # Compare the two models using bootstrap sampling and calculate ROC AUC score difference
        difference, ci_low, ci_high = bootstrap_auc_difference(y_test, test_scores[proposed], test_scores[baseline])

        print("")
        print(f"{proposed} verus {baseline}: AUC Difference = {difference:+.4f}, 95% CI ({ci_low:+.4f}, {ci_high:+.4f})")







###################################################################################################################
# OLD: Original clean_data() function (below) was replaced with the make_preprocessor() function that utilizes
# Scikit-Learn's Pipeline() and ColumnTransformer() classes.

# def clean_data(X_train, X_test):                         # Method to clean the data (Fill missing values, NaN, etc.)
#
#     numerical_columns = X_train.select_dtypes(include=[np.number]).columns # List only columns that are numeric datatype
#     category_columns = X_train.select_dtypes(exclude=[np.number]).columns  # List all columns that are not numeric data
#
#     #### Data cleaning for numerical datatype columns.
#     # Columns with number data --> Fill missing values with median
#     num_imputer = SimpleImputer(strategy='median')
#     num_imputer.fit(X_train[numerical_columns])            # Imputer calculates median value of numeric TRAINING columns
#     train_numerical = num_imputer.transform(X_train[numerical_columns])
#
#     # Apply medians from the TRAINING Set to any missing values in test set. --> Fixes values & avoids data leakage.
#     test_numerical = num_imputer.transform(X_test[numerical_columns])
#
#     # Double-Check to make sure num_imputer outputs match median for each column
#     #print(num_imputer.statistics_)
#     #print(X_train[numerical_columns].median().values)
#
#     # Scale the numerical data into a standard scale (all feature values roughly the same scale)
#     std_scaler = StandardScaler()
#     std_scaler.fit(train_numerical)
#     train_numerical = std_scaler.transform(train_numerical)
#     test_numerical = std_scaler.transform(test_numerical)      # Testset scaled with mean & standard dev from TRAINSET
#
#
#     #### Data cleaning for categorical (text) data type columns.
#     # The imputer fills empty categorical values with "Missing"
#     cat_imputer = SimpleImputer(strategy='constant', fill_value='Missing')
#     cat_imputer.fit(X_train[category_columns])
#     train_categorical = cat_imputer.transform(X_train[category_columns])
#     test_categorical = cat_imputer.transform(X_test[category_columns])
#
#     # One Hot Encode Categorical Values
#     # Need to turn categories (text) into numbers so ML algorithms can compute error/loss/gradient, etc.
#     # One-Hot Encode turns each category into a bit representation.
#     category_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
#         # Note: OneHotEncoder typically returns sparse matrix that is not compatible with Numpy array.
#         # sparse_output=False returns array compatible with Numpy.
#     category_encoder.fit(train_categorical)     # Teach / fit the one-hot encoder on the (categorial) TRAINING data
#     train_categorical = category_encoder.transform(train_categorical)
#     test_categorical = category_encoder.transform(test_categorical)
#
#     #print(type(train_numerical), np.shape(train_numerical))
#     #print(type(train_categorical), np.shape(train_categorical))
#
#     # Combine the prepared numerical and categorical attributes (columns) back together --> Same rows / records
#     X_train_cleaned = np.hstack([train_numerical, train_categorical])
#     X_test_cleaned = np.hstack([test_numerical, test_categorical])
#
#     # Build a list to keep column names. Used for feature selection below
#     feature_names = list(numerical_columns) + list(category_encoder.get_feature_names_out(category_columns))
#
#     return X_train_cleaned, X_test_cleaned, feature_names
