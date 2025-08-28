import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import pickle

# تعديل apply_one_hot_encoding علشان يرجّع الـencoder
def apply_one_hot_encoding(train_df, test_df, col, fill_value):
    one = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    if pd.isna(fill_value):
        train_df = train_df.dropna(subset=[col])
        test_df[col] = test_df[col].fillna('NA')
    else:
        train_df[col] = train_df[col].fillna(fill_value)
        test_df[col] = test_df[col].fillna(fill_value)

    one_hot_train = one.fit_transform(train_df[[col]])
    one_hot_test = one.transform(test_df[[col]])

    one_hot_train_df = pd.DataFrame(
        one_hot_train,
        columns=one.get_feature_names_out([col]),
        index=train_df.index
    )
    one_hot_test_df = pd.DataFrame(
        one_hot_test,
        columns=one.get_feature_names_out([col]),
        index=test_df.index
    )

    one_hot_train_df = one_hot_train_df.astype(int)
    one_hot_test_df = one_hot_test_df.astype(int)

    train_df = pd.concat([train_df, one_hot_train_df], axis=1)
    test_df = pd.concat([test_df, one_hot_test_df], axis=1)

    return train_df, test_df, one   # رجّعنا encoder


def full_preprocessing(train_df, test_df, save_path=None):
    saved_objects = { "encoders": {}, "maps": {}, "medians": {}, "means": {} }

    row_na_count = train_df.isna().sum(axis=1)
    high_na_rows = row_na_count[row_na_count >= 10]
    train_df.drop(high_na_rows.index,axis=0,inplace=True)

    # LotFrontage median by Neighborhood
    lotfrontage_median = train_df.groupby('Neighborhood')['LotFrontage'].median()
    saved_objects["medians"]["LotFrontage_by_Neighborhood"] = lotfrontage_median.to_dict()

    train_df['LotFrontage'] = train_df.groupby(
        ['Neighborhood']
    )['LotFrontage'].transform(lambda x: x.fillna(x.median()))

    test_df['LotFrontage'] = test_df['LotFrontage'].fillna(
        test_df['Neighborhood'].map(lotfrontage_median).fillna(train_df['LotFrontage'].mean())
    )

    # OneHot Example: GarageType
    train_df, test_df, enc = apply_one_hot_encoding(train_df, test_df, 'GarageType', 'NoGarage')
    saved_objects["encoders"]["GarageType"] = enc

    # MSZoning
    train_df, test_df, enc = apply_one_hot_encoding(train_df, test_df, 'MSZoning', np.nan)
    saved_objects["encoders"]["MSZoning"] = enc

    # باقي الـohe_cols
    ohe_cols = [
        'Street','LandContour','Condition1','BldgType','RoofStyle',
        'RoofMatl','Foundation','Heating','SaleType','SaleCondition','Electrical'
    ]
    for col in ohe_cols:
        train_df, test_df, enc = apply_one_hot_encoding(train_df, test_df, col, np.nan)
        saved_objects["encoders"][col] = enc

    # MasVnrType
    train_df, test_df, enc = apply_one_hot_encoding(train_df, test_df, 'MasVnrType', 'None')
    saved_objects["encoders"]["MasVnrType"] = enc

    drop_cols = ['Alley', 'GarageYrBlt', 'MiscFeature','MasVnrType']
    train_df.drop(columns=drop_cols, inplace=True)
    test_df.drop(columns=drop_cols, inplace=True)



    # Ordinal maps (نفس maps بتاعتك)
    CentralAir_map = {"N":0, "Y":1}
    lotshape_map = {'Reg': 0,'IR1': 1,'IR2': 2,'IR3': 3 }
    utilities_map = {'AllPub': 3, 'NoSewr': 2, 'NoSeWa': 1, 'ELO': 0}
    landslope_map = {'Gtl': 0, 'Mod': 1, 'Sev': 2}
    housestyle_map = {'1Story': 0,'1.5Unf': 1,'1.5Fin': 2,'2Story': 3,'2.5Unf': 4,'2.5Fin': 5,'SFoyer': 6,'SLvl': 7}
    Qual_map = {'Po': 0, 'Fa': 1, 'TA': 2, 'Gd': 3, 'Ex': 4}
    bsmt_map = {'NA': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
    bsmt_expo_map = {'NA': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4}
    bsmt_fin_map = {'NA': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
    electrical_map = {'SBrkr': 5,  'FuseA': 4,  'FuseF': 3,'FuseP': 2,'Mix': 1}
    functional_map = {'Sal': 0,   'Sev': 1,   'Maj2': 2,  'Maj1': 3,  'Mod': 4,   'Min2': 5,  'Min1': 6,  'Typ': 7}
    fireplace_map = {'NA': 0, 'Po': 1, 'Fa': 2,   'TA': 3,   'Gd': 4,   'Ex': 5}
    garage_finish_map = {'NA': 0,   'Unf': 1,  'RFn': 2, 'Fin': 3}
    paved_map = {'N': 0, 'P': 1, 'Y': 2}
    PoolQC_map = {'NA': 0, 'Fa': 1,'TA': 2,'Gd': 3,'Ex': 4}
    fence_map = {'NA': 0,'MnWw': 1,'MnPrv': 2,'GdWo': 3,'GdPrv': 4}

    ordinal_maps = {
        "CentralAir": CentralAir_map,
        "LotShape": lotshape_map,
        "HouseStyle": housestyle_map,
        "ExterCond": Qual_map,
        "ExterQual": Qual_map,
        "HeatingQC": Qual_map,
        "KitchenQual": Qual_map,
        "BsmtQual": bsmt_map,
        "BsmtCond": bsmt_map,
        "BsmtExposure": bsmt_expo_map,
        "BsmtFinType1": bsmt_fin_map,
        "BsmtFinType2": bsmt_fin_map,
        "Electrical": electrical_map,
        "Functional": functional_map,
        "GarageQual": fireplace_map,
        "FireplaceQu": fireplace_map,
        "GarageCond": fireplace_map,
        "GarageFinish": garage_finish_map,
        "PavedDrive": paved_map,
        "PoolQC": PoolQC_map,
        "Fence": fence_map,
        "Utilities": utilities_map,
        "LandSlope": landslope_map
    }

    # apply maps
    for col, mapping in ordinal_maps.items():
        train_df[f"{col}_ordinal"] = train_df[col].map(mapping)
        test_df[f"{col}_ordinal"] = test_df[col].map(mapping)
    saved_objects["maps"] = ordinal_maps

    drop_orig_cols = ['Id','YrSold','YearBuilt','YearRemodAdd','1stFlrSF','2ndFlrSF','BsmtFinSF1','BsmtFinSF2',
                      'GrLivArea','TotalBsmtSF','BsmtFullBath','FullBath','BsmtHalfBath','HalfBath','PoolArea']
    train_df.drop(columns=drop_orig_cols, inplace=True)
    test_df.drop(columns=drop_orig_cols, inplace=True)

    train_df['HasPool'] = train_df['PoolQC'].notna().astype(int)
    test_df['HasPool'] = test_df['PoolQC'].notna().astype(int)
    train_df.drop(columns=['PoolQC'], inplace=True)
    test_df.drop(columns=['PoolQC'], inplace=True)

    # باقي الكود زي ما هو ...
    numeric_train = train_df.select_dtypes('number')
    x_train = numeric_train.drop('SalePrice',axis=1)
    y_train = numeric_train['SalePrice']
    numeric_test = test_df.select_dtypes('number')

    # احفظ كل حاجة في pickle لو فيه save_path
    if save_path:
        with open(save_path, "wb") as f:
            pickle.dump(saved_objects, f)
        print(f"✅ Saved preprocessing objects to {save_path}")

    return train_df, test_df, x_train, y_train, numeric_test,saved_objects