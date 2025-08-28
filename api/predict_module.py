import pandas as pd
import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(__file__)  # path to the current folder (api)

def predict_new_data(new_data_df, 
                     preprocessing_path = os.path.join(BASE_DIR, "../preprocessing.pkl"),
                     scaler_path        = os.path.join(BASE_DIR, "../scaler.pkl"),
                     imputer_path       = os.path.join(BASE_DIR, "../imputer.pkl"),
                     model_path         = os.path.join(BASE_DIR, "../stacking_model.pkl")):
    # 1) Load saved objects
    with open(preprocessing_path, "rb") as f:
        preprocessing_objects = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(imputer_path, "rb") as f:
        imputer = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    # 2) Transform new data using saved preprocessing objects
    def transform_new_data(new_df, preprocessing_objects):
        encoders = preprocessing_objects["encoders"]
        maps = preprocessing_objects["maps"]
        medians = preprocessing_objects["medians"]

        row_na_count = new_df.isna().sum(axis=1)
        high_na_rows = row_na_count[row_na_count >= 10]
        new_df.drop(high_na_rows.index,axis=0,inplace=True)




        # معالجة القيم المفقودة
        for col, median_val in medians.get("numeric_cols", {}).items():
            if col in new_df.columns:
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
                new_df[col] = new_df[col].fillna(median_val)

        for col in medians.get("categorical_cols", []):
            if col in new_df.columns:
                new_df[col] = new_df[col].astype(str)
                new_df[col] = new_df[col].fillna("NA")

        # LotFrontage
        if "LotFrontage_by_Neighborhood" in medians:
            lotfrontage_map = medians["LotFrontage_by_Neighborhood"]
            if "Neighborhood" in new_df.columns:
                new_df["LotFrontage"] = new_df["LotFrontage"].fillna(
                    new_df["Neighborhood"].map(lotfrontage_map)
                )
                new_df["LotFrontage"] = new_df["LotFrontage"].fillna(
                    pd.Series(lotfrontage_map).mean()
                )

        for col in encoders.keys():
            if col in new_df.columns:
                new_df[col] = new_df[col].astype(str).fillna('NA')
        # OneHot encoding
        for col, enc in encoders.items():
            if col in new_df.columns:
                one_hot = enc.transform(new_df[[col]])
                one_hot_df = pd.DataFrame(
                    one_hot,
                    columns=enc.get_feature_names_out([col]),
                    index=new_df.index
                ).astype(int)
                new_df = pd.concat([new_df, one_hot_df], axis=1)
                
        # Ordinal encoding
        for col, mapping in maps.items():
            if col in new_df.columns:
                new_df[f"{col}_ordinal"] = new_df[col].map(mapping)
        drop_cols = ['Alley', 'GarageYrBlt', 'MiscFeature','MasVnrType']
        new_df.drop(columns=drop_cols, inplace=True)
        new_df['HasPool'] = new_df['PoolQC'].notna().astype(int)
        new_df.drop(columns=['PoolQC'], inplace=True)        


                

        drop_orig_cols = ['Id','YrSold','YearBuilt','YearRemodAdd','1stFlrSF','2ndFlrSF','BsmtFinSF1','BsmtFinSF2',
                      'GrLivArea','TotalBsmtSF','BsmtFullBath','FullBath','BsmtHalfBath','HalfBath','PoolArea']
        new_df.drop(columns=drop_orig_cols, inplace=True)
        

        numeric_new = new_df.select_dtypes("number")
        return numeric_new

    numeric_new = transform_new_data(new_data_df.copy(), preprocessing_objects)

    # 3) Scaling + Imputation

    new_scaled = scaler.transform(numeric_new)
    new_scaled = imputer.transform(new_scaled)

    # 4) Prediction
    predictions = model.predict(new_scaled)

    # 5) Prepare submission
    submission_df = pd.DataFrame({
        "Id": new_data_df["Id"] if "Id" in new_data_df.columns else np.arange(len(new_data_df)),
        "SalePrice": predictions
    })

    return predictions, submission_df
