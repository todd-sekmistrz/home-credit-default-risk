# README

## CIS 581: Final Project - Home Credit Default Risk Classification
### Name: Todd Sekmistrz


## Data
This project uses the **Home Credit Default Risk** (https://www.kaggle.com/competitions/home-credit-default-risk/data) dataset from Kaggle (which is not included in the repository).
1. Accept the competition terms & conditions and download the data.
2. Place the downloaded .csv files in a folder named 'home-credit-default-risk/' next to the 'home-credit-script.py'

## Running the Program

The primary program to run is **home_credit_script.py**.

Choose the desired run settings (lines 32-35): 
1. RUN_HYPERPARAMETER_TUNING:
   * Select RUN_HYPERPARAMETER_TUNING = True on line 33 then run home_credit_script.py.
   * Runs hyperparameter tuning using 5-fold cross validation on a smaller 60,000 sample subset of the training set. 
   * Outputs (prints) the recommended hyperparameter settings for each algorithm based on GridSearch and RandomizedSearchCV (XGBoost).
   * The hyperparameter search results will also be saved to a .csv file (one per algorithm).
   * Type in the selected hyperparameters as arguments for each model in the algorithms_to_run dictionary (lines 415-463).
     * Note: Already pre-populated with the highest performing hyperparameters from previous tuning.
   * After completing the hyperparameter tuning, set the run setting block back to RUN_HYPERPARAMETER_TUNING = False before moving to the next step.


2. RUN_TRAINING_SET_CV:
   * Set RUN_TRAINING_SET_CV = True (line 34). Then rerun the program.
   * Runs the full training set (245,000 samples) using the 5-fold cross validation using the hyperparameters entered as arguments above in the algorithms_to_run dictionary.
   * Outputs the ROC AUC per fold and the overall mean ROC AUC and standard deviation. 
   * Builds a confusion matrix for each algorithm. 


3. RUN_FINAL_TEST:
    * Set RUN_FINAL_TEST = True (line 35). 
    * Enter a baseline algorithm (line 649) and another "proposed" model for comparison (line 647).
      * Note: The "proposed" model for comparison is the best performing model from the training set (typically XGBoost).
    * Then re-run the program. 
    * This runs each algorithm with the selected hyperparameters on the final holdout test set (20% or ~61,500 samples). 
    * Outputs the ROC AUC of each model on the test set. 
    * Also outputs a bootstrap difference comparison that creates a 95% confidence interval for the "proposed" model. 