import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# --------------------------
# Helper function: One-hot encoding
# --------------------------
def apply_one_hot_encoding(train_df, test_df, col, fill_value):
    one = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    if pd.isna(fill_value):
        train_df = train_df.dropna(subset=[col])
        test_df[col] = test_df[col].fillna('NA')
    else:
        train_df[col] = train_df[col].fillna(fill_value)
        test_df[col] = test_df[col].fillna(fill_value)

    # Transform
    one_hot_train = one.fit_transform(train_df[[col]])
    one_hot_test = one.transform(test_df[[col]])

    # DataFrames
    one_hot_train_df = pd.DataFrame(one_hot_train, columns=one.get_feature_names_out([col]), index=train_df.index).astype(int)
    one_hot_test_df  = pd.DataFrame(one_hot_test, columns=one.get_feature_names_out([col]), index=test_df.index).astype(int)

    # Concatenate
    train_df = pd.concat([train_df, one_hot_train_df], axis=1)
    test_df  = pd.concat([test_df, one_hot_test_df], axis=1)

    return train_df, test_df


# --------------------------
# Full preprocessing pipeline
# --------------------------
def full_preprocessing(train_df, test_df):

    # --------------------------
    # Drop high NA rows
    # --------------------------
    row_na_count = train_df.isna().sum(axis=1)
    high_na_rows = row_na_count[row_na_count >= 10]
    train_df.drop(high_na_rows.index, axis=0, inplace=True)

    # --------------------------
    # Fill categorical NAs
    # --------------------------
    cat_cols = ['MSZoning', 'Utilities', 'Functional', 'Exterior1st', 'Exterior2nd',
                'BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2',
                'GarageFinish','GarageQual','GarageCond','Fence','Alley']

    for col in cat_cols:
        test_df[col] = test_df[col].fillna('NA')

    # --------------------------
    # Fill numeric NAs
    # --------------------------
    num_cols = ['LotFrontage','MasVnrArea','GarageYrBlt','BsmtFinSF1','BsmtFinSF2',
                'BsmtUnfSF','TotalBsmtSF','GarageArea']

    for col in num_cols:
        test_df[col] = test_df[col].fillna(test_df[col].mean())

    # --------------------------
    # Group-based median filling
    # --------------------------
    train_df['LotFrontage'] = train_df.groupby(['Neighborhood'])['LotFrontage'].transform(lambda x: x.fillna(x.median()))
    test_df['LotFrontage']  = train_df.groupby(['Neighborhood'])['LotFrontage'].transform(lambda x: x.fillna(x.median()))
    test_df['LotFrontage']  = test_df['LotFrontage'].fillna(train_df['LotFrontage'].mean())

    # --------------------------
    # One-hot for GarageType
    # --------------------------
    #train_df, test_df = apply_one_hot_encoding(train_df, test_df, 'GarageType', 'NoGarage')
    train_df['GarageType'] = train_df['GarageType'].fillna('NA')
    train_df['HasGarage'] = (train_df['GarageType'] != 'NA').astype(int)
    test_df['HasGarage']  = (test_df['GarageType'] != 'NA').astype(int)
    train_df.drop(columns=['GarageType'], inplace=True)
    test_df.drop(columns=['GarageType'], inplace=True)


    train_df['HasPool'] = train_df['PoolQC'].notna().astype(int)
    test_df['HasPool'] = test_df['PoolQC'].notna().astype(int)
    train_df.drop(columns=['PoolQC'], inplace=True)
    test_df.drop(columns=['PoolQC'], inplace=True)



    train_df['HasMisc'] = (train_df['MiscVal'] > 0).astype(int)
    test_df['HasMisc']  = (test_df['MiscVal'] > 0).astype(int)
    #train_df['MiscVal_log'] = np.log1p(train_df['MiscVal'])
    #test_df['MiscVal_log']  = np.log1p(test_df['MiscVal'])

    train_df.drop(columns=['MiscVal'], inplace=True)
    test_df.drop(columns=['MiscVal'], inplace=True)






    # --------------------------
    # Fill MasVnrArea & Electrical
    # --------------------------
    train_df['MasVnrArea'].fillna(0, inplace=True)
    test_df['MasVnrArea'].fillna(0, inplace=True)
    train_df['Electrical'].fillna('SBrkr', inplace=True)
    test_df['Electrical'].fillna('SBrkr', inplace=True)

    # --------------------------
    # Drop unnecessary columns
    # --------------------------
    drop_cols = ['Alley', 'GarageYrBlt', 'MiscFeature','MasVnrType']
    train_df.drop(columns=drop_cols, inplace=True)
    test_df.drop(columns=drop_cols, inplace=True)

    # --------------------------
    # Fill remaining numeric/categorical NaNs
    # --------------------------
    numeric_cols = ["BsmtHalfBath","BsmtFullBath","GarageCars","GarageArea"]
    test_df[numeric_cols] = test_df[numeric_cols].fillna(test_df[numeric_cols].mean())

    categorical_cols = ["MSZoning","Utilities","Functional","Exterior1st","Exterior2nd","KitchenQual","SaleType"]
    for col in categorical_cols:
        test_df[col] = test_df[col].fillna(test_df[col].mode()[0])

    # --------------------------
    # Convert types & one-hot encoding
    # --------------------------
    train_df["MSSubClass"] = train_df["MSSubClass"].astype(str)
    test_df["MSSubClass"]  = test_df["MSSubClass"].astype(str)

    train_df, test_df = apply_one_hot_encoding(train_df, test_df, 'MSZoning', np.nan)
    #'SaleType',  'SaleCondition'
    ohe_cols = ['Street', 'LandContour', 'Condition1','BldgType', 'RoofStyle', 'RoofMatl', 
                'Foundation', 'Heating','Electrical','SaleType',  'SaleCondition']
    for col in ohe_cols:
        train_df, test_df = apply_one_hot_encoding(train_df, test_df, col, np.nan)


    sale_type_avg = train_df.groupby('SaleType')['SalePrice'].mean().to_dict()
    sale_cond_avg = train_df.groupby('SaleCondition')['SalePrice'].mean().to_dict()

    train_df['SaleType_avg'] = train_df['SaleType'].map(sale_type_avg)
    test_df['SaleType_avg'] = test_df['SaleType'].map(sale_type_avg)

    train_df['SaleCond_avg'] = train_df['SaleCondition'].map(sale_cond_avg)
    test_df['SaleCond_avg'] = test_df['SaleCondition'].map(sale_cond_avg)

    train_df.drop(columns=['SaleType','SaleCondition'], inplace=True)
    test_df.drop(columns=['SaleType','SaleCondition'], inplace=True)


    #train_df, test_df = apply_one_hot_encoding(train_df, test_df, 'MasVnrType', 'None')

    # --------------------------
    # LotConfig flags
    # --------------------------
    train_df["IsCulDSac"] = (train_df["LotConfig"] == "CulDSac").astype(int)
    train_df["IsCorner"]  = (train_df["LotConfig"] == "Corner").astype(int)
    test_df["IsCulDSac"]  = (test_df["LotConfig"] == "CulDSac").astype(int)
    test_df["IsCorner"]   = (test_df["LotConfig"] == "Corner").astype(int)

    # --------------------------
    # Fill basement and other categorical NAs
    # --------------------------
    #PoolQC,GarageType
    fill_na_cols = ['BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2',
                    'GarageFinish','GarageQual','GarageCond','FireplaceQu','Fence']
    for col in fill_na_cols:
        train_df[col] = train_df[col].fillna('NA')
        test_df[col]  = test_df[col].fillna('NA')

    # --------------------------
    # Ordinal encoding
    # --------------------------
    def ordinal_encoding(maps, cols):
        for idx, map_ in enumerate(maps):
            train_df[f"{cols[idx]}_ordinal"] = train_df[cols[idx]].map(map_)
            test_df[f"{cols[idx]}_ordinal"]  = test_df[cols[idx]].map(map_)

    # Define maps & columns (as in original code)
    ordinal_maps = []
    ordinal_cols = []

    CentralAir_map = {"N":0, "Y":1}
    lotshape_map = {'Reg':0,'IR1':1,'IR2':2,'IR3':3}
    utilities_map = {'AllPub':3, 'NoSewr':2, 'NoSeWa':1, 'ELO':0}
    landslope_map = {'Gtl':0, 'Mod':1, 'Sev':2}
    housestyle_map = {'1Story':0,'1.5Unf':1,'1.5Fin':2,'2Story':3,'2.5Unf':4,'2.5Fin':5,'SFoyer':6,'SLvl':7}
    Qual_map = {'Po':0, 'Fa':1, 'TA':2, 'Gd':3, 'Ex':4}
    bsmt_map = {'NA':0, 'Po':1, 'Fa':2, 'TA':3, 'Gd':4, 'Ex':5}
    bsmt_expo_map = {'NA':0, 'No':1, 'Mn':2, 'Av':3, 'Gd':4}
    bsmt_fin_map = {'NA':0, 'Unf':1, 'LwQ':2, 'Rec':3, 'BLQ':4, 'ALQ':5, 'GLQ':6}
    electrical_map = {'SBrkr':5, 'FuseA':4, 'FuseF':3,'FuseP':2,'Mix':1}
    functional_map = {'Sal':0,'Sev':1,'Maj2':2,'Maj1':3,'Mod':4,'Min2':5,'Min1':6,'Typ':7}
    fireplace_map = {'NA':0, 'Po':1,'Fa':2,'TA':3,'Gd':4,'Ex':5}
    garage_finish_map = {'NA':0,'Unf':1,'RFn':2,'Fin':3}
    paved_map = {'N':0,'P':1,'Y':2}
    #PoolQC_map = {'NA':0,'Fa':1,'TA':2,'Gd':3,'Ex':4}
    fence_map = {'NA':0,'MnWw':1,'MnPrv':2,'GdWo':3,'GdPrv':4}

    #,PoolQC_map
    ordinal_maps.extend([CentralAir_map,lotshape_map,housestyle_map,Qual_map,Qual_map,Qual_map,Qual_map,
                         bsmt_map,bsmt_map,bsmt_expo_map,bsmt_fin_map,bsmt_fin_map,electrical_map,functional_map,
                         fireplace_map,fireplace_map,fireplace_map,garage_finish_map,paved_map,fence_map,
                         utilities_map,landslope_map])
    #PoolQC
    ordinal_cols.extend(['CentralAir','LotShape','HouseStyle','ExterCond','ExterQual','HeatingQC','KitchenQual',
                         'BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2','Electrical','Functional',
                         'GarageQual','FireplaceQu','GarageCond','GarageFinish','PavedDrive','Fence','Utilities','LandSlope'])

    ordinal_encoding(ordinal_maps, ordinal_cols)

    # --------------------------
    # Neighborhood & MSSubClass averages
    # --------------------------
    Neighborhood_avg_price = dict(train_df.groupby('Neighborhood')['SalePrice'].mean())
    train_df['Neighborhood_avg_price'] = train_df['Neighborhood'].map(Neighborhood_avg_price)
    test_df['Neighborhood_avg_price']  = test_df['Neighborhood'].map(Neighborhood_avg_price)

    MSSubClass_avg_prices = train_df.groupby('MSSubClass')['SalePrice'].mean().to_dict()
    train_df['MSSubClass_avg_prices'] = train_df['MSSubClass'].map(MSSubClass_avg_prices)
    test_df['MSSubClass_avg_prices']  = test_df['MSSubClass'].map(MSSubClass_avg_prices)

    MSZoning_avg_prices = train_df.groupby('MSZoning')['SalePrice'].mean().to_dict()
    train_df['MSZoning_avg_prices'] = train_df['MSZoning'].map(MSZoning_avg_prices)
    test_df['MSZoning_avg_prices']  = test_df['MSZoning'].map(MSZoning_avg_prices)

    # --------------------------
    # Feature engineering: ages, totals, porches
    # --------------------------
    train_df['HouseAgeAtSale']   = train_df['YrSold'] - train_df['YearBuilt']
    test_df['HouseAgeAtSale']    = test_df['YrSold'] - test_df['YearBuilt']
    train_df['houseremodelage']  = train_df['YrSold'] - train_df['YearRemodAdd']
    test_df['houseremodelage']   = test_df['YrSold'] - test_df['YearRemodAdd']

    train_df['totalsf'] = train_df['1stFlrSF'] + train_df['2ndFlrSF'] + train_df['BsmtFinSF1'] + train_df['BsmtFinSF2']
    test_df['totalsf']  = test_df['1stFlrSF'] + test_df['2ndFlrSF'] + test_df['BsmtFinSF1'] + test_df['BsmtFinSF2']

    train_df['totalarea']   = train_df['GrLivArea'] + train_df['TotalBsmtSF']
    test_df['totalarea']    = test_df['GrLivArea'] + test_df['TotalBsmtSF']

    train_df['totalbaths']  = train_df['BsmtFullBath'] + train_df['FullBath'] + 0.5*(train_df['BsmtHalfBath']+train_df['HalfBath'])
    test_df['totalbaths']   = test_df['BsmtFullBath'] + test_df['FullBath'] + 0.5*(test_df['BsmtHalfBath']+test_df['HalfBath'])

    train_df['totalporchsf'] = train_df['OpenPorchSF'] + train_df['3SsnPorch'] + train_df['EnclosedPorch'] + train_df['ScreenPorch'] + train_df['WoodDeckSF']
    test_df['totalporchsf']  = test_df['OpenPorchSF'] + test_df['3SsnPorch'] + test_df['EnclosedPorch'] + test_df['ScreenPorch'] + test_df['WoodDeckSF']

    train_df['totalclosedporch'] =  train_df['3SsnPorch'] + train_df['EnclosedPorch'] + train_df['ScreenPorch'] 
    test_df['totalclosedporch']  =  test_df['3SsnPorch'] + test_df['EnclosedPorch'] + test_df['ScreenPorch'] 

    train_df['totalopenporch'] = train_df['OpenPorchSF'] + train_df['WoodDeckSF']
    test_df['totalopenporch'] = test_df['OpenPorchSF'] + test_df['WoodDeckSF']

    train_df['has_porch'] = (train_df['totalporchsf'] > 0).astype(int)
    test_df['has_porch'] = (test_df['totalporchsf'] > 0).astype(int)

    train_df['big_porch'] = (train_df['totalporchsf'] >= 100).astype(int)
    test_df['big_porch'] = (test_df['totalporchsf'] >= 100).astype(int)

    #train_df.drop(columns=['totalporchsf'], inplace=True)
    #test_df.drop(columns=['totalporchsf'], inplace=True)

    # --------------------------
    # Drop original columns
    # --------------------------
    #,'OpenPorchSF','3SsnPorch','EnclosedPorch','ScreenPorch','WoodDeckSF'
    drop_orig_cols = ['Id','YrSold','YearBuilt','YearRemodAdd','1stFlrSF','2ndFlrSF','BsmtFinSF1','BsmtFinSF2',
                      'GrLivArea','TotalBsmtSF','BsmtFullBath','FullBath','BsmtHalfBath','HalfBath','PoolArea']
    train_df.drop(columns=drop_orig_cols, inplace=True)
    test_df.drop(columns=drop_orig_cols, inplace=True)

    # --------------------------
    # Reset index & split X/y
    # --------------------------
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    numeric_train = train_df.select_dtypes('number')
    x_train = numeric_train.drop('SalePrice', axis=1)
    y_train = numeric_train['SalePrice']
    numeric_test = test_df.select_dtypes('number')

    return train_df, test_df, x_train, y_train, numeric_test