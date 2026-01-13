import os
import joblib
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

MODEL_FILE = "model.pkl"
PIPELINE_FILE = 'pipeline.pkl'

def build_pipeline(numerical_attributes, categorical_attributes):
    num_pipeline = Pipeline([("imputer", SimpleImputer(strategy='median')),("scaler", StandardScaler())]) # Imputer fills the NaN values with median, StanderdScaler scales the values of any column to a specific range say[-1,1]

    # b. categorical columns
    cat_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown='ignore'))]) # this encoder will encode the cat_values as num_values as 1 and keeping others as 0 results in adding more columns to dataset.

    # 6. Construct the full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, numerical_attributes),
        ("cat", cat_pipeline, categorical_attributes)
    ])
    
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    housing = pd.read_csv("housing.csv")

    #2. Creating Stratified Testset
    housing['income_cat'] = pd.cut(housing['median_income'],
                                bins= [0, 1.5, 3, 4.5, 6, np.inf], 
                                labels= [1,2,3,4,5])

    # #Preparing a variable to split data(shuffled)
    split = StratifiedShuffleSplit(n_splits= 1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        strat_train_set = housing.loc[train_index].drop('income_cat', axis= 1)
        housing.loc[test_index].drop('income_cat', axis= 1).to_csv('input.csv', index=False)
    
    housing_data_train_labels= strat_train_set['median_house_value'].copy()
    housing_data_train_features= strat_train_set.drop('median_house_value', axis=1).copy()

    numerical_attributes = housing_data_train_features.drop('ocean_proximity', axis= 1).columns.tolist()
    # print(numerical_attribures)
    categorical_attributes = ['ocean_proximity']

    pipeline = build_pipeline(numerical_attributes, categorical_attributes)
    housing_data_train_feature_prepared = pipeline.fit_transform(housing_data_train_features) # Got a numpy array
    # print(housing_data_train_feature_prepared)
    
    #3. Training the mmodel
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_data_train_feature_prepared, housing_data_train_labels)
    
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is trained. Congrats!")
    
else:
    #4. Doing Inference
    model= joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv('input.csv')
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions
    
    input_data.to_csv('output.csv', index=False)
    print("Inference is completed, Result saved to output.csv, Enjoy!")