import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import cross_val_score

# ## PART ONE: DATA PREPARATION

#1. Load the Dataset
housing = pd.read_csv("housing.csv")

#2. Creating Stratified Testset
housing['income_cat'] = pd.cut(housing['median_income'],
                               bins= [0, 1.5, 3, 4.5, 6, np.inf], 
                               labels= [1,2,3,4,5])

# #Preparing a variable to split data(shuffled)
split = StratifiedShuffleSplit(n_splits= 1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis= 1)
    strat_test_set = housing.loc[test_index].drop('income_cat', axis=1) # set this aside
    
# # Will work on copy of training set
housing_data_train_main = strat_train_set.copy()

#3. Seperate features and labels
housing_data_train_labels= housing_data_train_main['median_house_value'].copy()
housing_data_train_features= housing_data_train_main.drop('median_house_value', axis=1).copy()

# print(housing_data_train_features, housing_data_train_labels)

#4. list the numerical and categorical columns to get a list as which are the numerical columns and which are categorical.(as list)
numerical_attribures = housing_data_train_features.drop('ocean_proximity', axis= 1).columns.tolist()
# print(numerical_attribures)
categorical_attributes = ['ocean_proximity']

#5. Making pipeline for 
#   a. numerical columns
num_pipeline = Pipeline([("imputer", SimpleImputer(strategy='median')),("scaler", StandardScaler())]) # Imputer fills the NaN values with median, StanderdScaler scales the values of any column to a specific range say[-1,1]

#   b. categorical columns
cat_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown='ignore'))]) # this encoder will encode the cat_values as num_values as 1 and keeping others as 0 results in adding more columns to dataset.

# 6. Construct the full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, numerical_attribures),
    ("cat", cat_pipeline, categorical_attributes)
])

#7. Transform the data
housing_data_train_features_prepared= full_pipeline.fit_transform(housing_data_train_features)
print(housing_data_train_features_prepared.shape)


## PART TWO: MODEL TRAINING

#8. Select and train a model

## Linear Regression Model
linear_reg_model = LinearRegression()
linear_reg_model.fit(housing_data_train_features_prepared, housing_data_train_labels)  
linear_reg_model_predictions = linear_reg_model.predict(housing_data_train_features_prepared)
# linear_rmse = root_mean_squared_error(housing_data_train_labels, linear_reg_model_predictions)
linear_reg_rmses = -cross_val_score(linear_reg_model, housing_data_train_features_prepared, housing_data_train_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Linear Regression Model", pd.Series(linear_reg_rmses).describe())
# print(f"The root mean sqared Error for Linear Regression Model is: {linear_rmse}")

# ## Decision Tree Regressor
decisionTree_reg = DecisionTreeRegressor()
decisionTree_reg.fit(housing_data_train_features_prepared, housing_data_train_labels)
decisionTree_reg_predictions = decisionTree_reg.predict(housing_data_train_features_prepared)
# decisionTree_rmse = root_mean_squared_error(housing_data_train_labels, decisionTree_reg_preductions)
decisionTree_rmses = -cross_val_score(decisionTree_reg, housing_data_train_features_prepared, housing_data_train_labels ,scoring= "neg_root_mean_squared_error" ,cv = 10)
print("Decision Tree Regrassor",pd.Series(decisionTree_rmses).describe())

# print(f"The root mean sqared Error for Decision Tree Regressor is: {decisionTree_rmse}")

# ## Random Forest Regressor
RandomForest_reg = RandomForestRegressor()
RandomForest_reg.fit(housing_data_train_features_prepared, housing_data_train_labels)
RandomForest_reg_predictions= RandomForest_reg.predict(housing_data_train_features_prepared)
# RandomForest_rmse = root_mean_squared_error(housing_data_train_labels, RandomForest_reg_predictions)
RandomForest_rmses = -cross_val_score(RandomForest_reg, housing_data_train_features_prepared, housing_data_train_labels,  scoring="neg_root_mean_squared_error" , cv= 10)
# print(f"The root mean sqared Error for Random Forest Regressor is: {RandomForest_rmse}")
print("Random Forest Regressor: ",pd.Series(RandomForest_rmses).describe())

#9. Cross-Validation
