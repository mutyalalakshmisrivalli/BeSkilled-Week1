import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

df = pd.read_csv("train.csv")

print("Dataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])

le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(df[["Embarked"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(["Embarked"]),
    index=df.index
)

df = pd.concat([df.drop(columns=["Embarked"]), encoded_df], axis=1)

sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()

df.to_csv("cleaned_titanic.csv", index=False)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nCleaned Dataset Saved Successfully!")
