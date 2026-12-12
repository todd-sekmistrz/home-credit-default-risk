import pandas as pd

# Note: This file was only used to look at the csv files for data exploration purposes.

# Options show pandas shows all columns
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

PREV_APP_INFO = 'home-credit-default-risk/previous_application.csv'

df_to_read = pd.read_csv(PREV_APP_INFO)

print(df_to_read.head(20))
