# import pandas as pd

# df = pd.read_csv("Data/energydata_complete.csv", parse_dates=["date"])
# # print(df[["date", "Appliances"]].head())
# # print(df.columns)

# # print(df.info())
# df = df.sort_values("date")
# df["previous_usage"] = df["Appliances"].shift(1)
# # print(df[["date", "Appliances", "previous_usage"]].head(12))


# df["expected"] = df["Appliances"].shift(1).rolling(6).mean()
# df["gap"] = df["Appliances"] - df["expected"]

# threshold = 100
# df["alert"] = df["gap"] > threshold
# # print(df[["date", "Appliances", "expected", "gap", "alert"]].head(30))


# train_end = int(len(df) * 0.70)
# val_end = int(len(df) * 0.85)

# train = df.iloc[:train_end]
# validation = df.iloc[train_end:val_end]
# test = df.iloc[val_end:]
# training_rows = train.dropna(subset=["previous_usage"])

# X_train = training_rows[features]
# y_train = training_rows["Appliances"]



# # print("Train rows:", len(train))
# # # print("Validation rows:", len(validation))
# # # print("Test rows:", len(test))

# print("Training rows with previous usage:", len(training_rows))







import pandas as pd

df = pd.read_csv("Data/energydata_complete.csv", parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)


# Feature Engineering

df["previous_usage"] = df["Appliances"].shift(1)

df["lag_2"] = df["Appliances"].shift(2)
df["lag_3"] = df["Appliances"].shift(3)

df["rolling_mean_3"] = df["Appliances"].shift(1).rolling(3).mean()
df["rolling_mean_6"] = df["Appliances"].shift(1).rolling(6).mean()
df["rolling_std_6"] = df["Appliances"].shift(1).rolling(6).std()

df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.dayofweek


# Historical baseline

df["expected"] = df["rolling_mean_6"]
df["gap"] = df["Appliances"] - df["expected"]

threshold = 100
df["alert"] = df["gap"] > threshold


# Chronological data splitting

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

train = df.iloc[:train_end]
validation = df.iloc[train_end:val_end]
test = df.iloc[val_end:]


# Feature selection

features = [
    "previous_usage",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_6",
    "hour",
    "day_of_week"
]

training_rows = train.dropna(subset=features)

X_train = training_rows[features]
y_train = training_rows["Appliances"]


print("Training rows:", len(training_rows))
print("Total features:", len(features))
print("Features:", features)