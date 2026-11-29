import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from reproduce_comparison import CATS, BASE_NUM, GIS, make_x, median_city

df = pd.read_csv("../data/rentals_v3.csv")
text_cols = sorted(c for c in df.columns if c.startswith("txt_"))
features = CATS + BASE_NUM + text_cols + GIS
X = make_x(df, features)
y = df["price"].to_numpy("float")
groups = (df["city"].fillna("UNKNOWN").astype(str) + "|" + df["district"].fillna("UNKNOWN").astype(str))

#Odzzielam zbior testowy 
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=67)
train_idx, test_idx = next(split.split(X, y, groups))

X_train = X.iloc[train_idx].reset_index(drop=True)
y_train = y[train_idx]
groups_train = groups.iloc[train_idx].reset_index(drop=True)

folds = GroupKFold(n_splits=3)

configs = list(product(
    [6, 8], #depth
    [0.03, 0.05], #learning rate
    [3, 8] #l2_leaf_reg 
))

results = []

for depth, rate, l2 in configs:
    errors = []

    for train, val in folds.split(X_train, y_train, groups_train):
        model = CatBoostRegressor(
            iterations=500,
            depth=depth,
            learning_rate=rate,
            l2_leaf_reg=l2,
            loss_function="RMSE",
            random_seed=42,
            verbose=False
        )

        model.fit(
            X_train.iloc[train],
            y_train[train],
            cat_features=CATS
        )

        prediction = model.predict(X_train.iloc[val])
        prediction = np.maximum(0, prediction)

        mae = mean_absolute_error(y_train[val], prediction)
        errors.append(mae)

    avg_mae = np.mean(errors)

    results.append({
        "depth": depth,
        "learning_rate": rate,
        "l2_leaf_reg": l2,
        "MAE": avg_mae
    })

    print(depth, rate, l2, round(avg_mae, 2))

results = pd.DataFrame(results)
results = results.sort_values("MAE").reset_index(drop=True)

Path("wyniki_tuning").mkdir(exist_ok=True)
results.to_csv("wyniki_tuning/results.csv", index=False)

best = results.iloc[0]

print("\nNajlepsza konfiguracja:")
print(best)

#Porównanie konfiguracji 
labels = []

for _, row in results.iterrows():
    label = (
        f"d={int(row['depth'])}, "
        f"lr={row['learning_rate']}, "
        f"l2={int(row['l2_leaf_reg'])}"
    )
    labels.append(label)

plt.figure(figsize=(9, 5))
plt.barh(labels, results["MAE"])
plt.gca().invert_yaxis()

plt.xlabel("MAE [zł]")
plt.title("Dobór hiperparametrów CatBoost")
plt.tight_layout()

plt.savefig("wyniki_tuning/tuning.png", dpi=160)
plt.show()

model = CatBoostRegressor(
    iterations=500,
    depth=int(best["depth"]),
    learning_rate=float(best["learning_rate"]),
    l2_leaf_reg=float(best["l2_leaf_reg"]),
    loss_function="RMSE",
    random_seed=13,
    verbose=True
)

model.fit(
    X.iloc[train_idx],
    y[train_idx],
    cat_features=CATS
)

prediction = model.predict(X.iloc[test_idx])
prediction = np.maximum(0, prediction)

test_mae = mean_absolute_error(y[test_idx], prediction)

baseline = median_city(df, train_idx, test_idx)
baseline_mae = mean_absolute_error(y[test_idx], baseline)

print("\nTest MAE:", round(test_mae, 2))
print("Baseline MAE:", round(baseline_mae, 2))