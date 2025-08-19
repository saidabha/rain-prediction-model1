import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')



df1 = pd.read_csv("F1 Weather(2023-2018).csv")
df2 = pd.read_csv("weather_features_v4.csv")

print("DF1:")
print(df1.info())
print(df1.head())

print("DF2:")
print(df2.info())
print(df2.head())




df = df2.copy()
df['Rain'] = df['precipitation'].apply(lambda x: 1 if x > 0 else 0)

features = ['temperature', 'precipitation']
df = df[features + ['Rain']]
df.dropna(inplace=True)
dfn = df1.copy()
dfn['Rain'] = dfn['Rainfall'].apply(lambda x: 1 if x == True else 0)

features = ['Humidity','Pressure','Rainfall','TrackTemp','WindDirection',  'WindSpeed']
dfn = dfn[features + ['Rain']]
dfn.dropna(inplace=True)




all_columns = list(set(df.columns).union(set(dfn.columns)))
for col in all_columns:
    if col not in df.columns:
        df[col] = None

for col in all_columns:
    if col not in dfn.columns:
        dfn[col] = None

df = df[all_columns]
dfn = dfn[all_columns]

print("df shape:", df.shape)
print("dfn shape:", dfn.shape)
print("df type:", type(df))
print("dfn type:", type(dfn))

import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
combined_df = pd.concat([df, dfn], axis=0)

X = combined_df.drop('Rain', axis=1)
y = combined_df['Rain']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = make_pipeline(
    StandardScaler(),
    HistGradientBoostingClassifier(random_state=42)
)
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, 'rain_predictor_all_features.pkl')
print("✅ HistGradientBoostingClassifier model trained and saved.")
X = combined_df.drop('Rain', axis=1)
print(X.columns.tolist())

y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy on Test Set: {accuracy * 100:.2f}%")
