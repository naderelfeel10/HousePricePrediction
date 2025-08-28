import pickle
import numpy as np
import pandas as pd
import preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# 1) Preprocessing
train_df, test_df, x_train, y_train, numeric_test, saved_objects = preprocessing.full_preprocessing(train, test)

print(train_df.shape, test_df.shape, y_train.shape, x_train.shape, numeric_test.shape)

# 2) Scaling + Imputation
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
test_scaled = scaler.transform(numeric_test)

imputer = SimpleImputer(strategy='mean')
x_train_scaled = imputer.fit_transform(x_train_scaled)
test_scaled = imputer.transform(test_scaled)

# 3) Model
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(x_train_scaled, y_train, verbose=50)

# 4) Evaluation
y_train_pred = xgb_model.predict(x_train_scaled)
r2 = r2_score(y_train, y_train_pred)
rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
print(f"R² on training set: {r2:.8f}")
print(f"RMSE on training set: {rmse:.2f}")

# 5) Prediction for test
y_test_pred = xgb_model.predict(test_scaled)
submission_df = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': y_test_pred
})
submission_df.to_csv("submission_xgb.csv", index=False)

# 6) Save everything
with open("xgb_model.pkl", "wb") as f:
    pickle.dump(xgb_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)

with open("preprocessing.pkl", "wb") as f:
    pickle.dump(saved_objects, f)

print("✅ Pickle files saved: xgb_model.pkl, scaler.pkl, imputer.pkl, preprocessing.pkl")