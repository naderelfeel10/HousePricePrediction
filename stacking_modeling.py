import numpy as np
import pandas as pd
import preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import StackingRegressor, VotingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_percentage_error
import lightgbm as lgb
import pickle

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train_df,test_df,x_train,y_train,numeric_test,saved_objects = preprocessing.full_preprocessing(train, test)
print(train_df.shape, test_df.shape, y_train.shape,x_train.shape,numeric_test.shape)

# Imputation first
imputer = SimpleImputer(strategy='mean')
x_train_imputed = imputer.fit_transform(x_train)
test_imputed = imputer.transform(numeric_test)

# Scaling after imputation
scaler = StandardScaler()
x_train_scalled = scaler.fit_transform(x_train_imputed)
test_scaled = scaler.transform(test_imputed)



# Ridge
ridge = Ridge(alpha=10)

# XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# LightGBM
lgb_model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Stacking
stack_model = StackingRegressor(
    estimators=[
        ('ridge', ridge),
        ('xgb', xgb_model),
        ('lgb', lgb_model)
    ],
    final_estimator=Ridge()
)

# Fit
stack_model.fit(x_train_scalled, y_train)

# Predict
y_train_pred = stack_model.predict(x_train_scalled)
y_test_pred = stack_model.predict(test_scaled)

# Metrics
r2 = r2_score(y_train, y_train_pred)
rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))

print(f"R² on training set: {r2:.8f}")
print(f"RMSE on training set: {rmse:.2f}")


submission_df = pd.DataFrame({
    'Id': np.arange(1461, 1461 + len(y_test_pred)),  # IDs تبدأ من 1461
    'SalePrice': y_test_pred
})

submission_df.to_csv("submission_stack.csv", index=False)

print("✅ File saved: submission_stack.csv")

# 6) Save everything
with open("stacking_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)

with open("preprocessing.pkl", "wb") as f:
    pickle.dump(saved_objects, f)

print("✅ Pickle files saved: stacking_model.pkl, scaler.pkl, imputer.pkl, preprocessing.pkl")