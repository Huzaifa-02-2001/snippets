import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split



pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)

df =pd.read_csv("./Titanic-Dataset.csv")



missing_info_count = df.isnull().sum()
missing_info_avg = df.isnull().mean() * 100

missing_info = pd.DataFrame({'count' : missing_info_count , 'percentage' : missing_info_avg})
missing_info = missing_info[missing_info['count']>0].sort_values('percentage',ascending=False)


print(missing_info)
# df.drop(columns=['Cabin'])
#
#
# df['Age_was_missing'] = df['Age'].isnull().astype(int)

# X= df.drop("Survived",axis=1)
#
# y= df["Survived"]

# X_train,X_test,y_train,y_test =train_test_split(X,y,test_size=0.2,random_state=42)
#
# KNN_imputer =KNNImputer(n_neighbors=5)
# X_train_impute = KNN_imputer.fit_transform(X_train)
# X_test_impute = KNN_imputer.transform(X_test)


# print(df.head())



