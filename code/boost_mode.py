import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from reproduce_comparison import CATS, BASE_NUM, GIS, make_x

df = pd.read_csv("../data/rentals_v3.csv")
text_cols = sorted(c for c in df.columns if c.startswith("txt_"))
features = CATS + BASE_NUM + text_cols + GIS

X = make_x(df, features)
y = df["price"].to_numpy(float)

groups = (
    df["city"].fillna("UNKNOWN").astype(str)
    + " | "
    + df["district"].fillna("UNKNOWN").astype(str)
)

folds = list(GroupKFold(n_splits=5).split(X, y, groups))

# Hipoteza: Ordered uzyska nizszy MAE niz Plain
modes = ["Plain", "Ordered"]
fold_results = []
summary = []

for mode in modes:
    predictions = np.zeros(len(df))
    for fold, (train, test) in enumerate(folds, 1):
        model = CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3,
            random_strength=1,
            loss_function="RMSE",
            boosting_type=mode,
            random_seed=25,
            thread_count=6,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X.iloc[train],
            y[train],
            cat_features=CATS
        )

        pred = np.maximum(0, model.predict(X.iloc[test]))
        predictions[test] = pred
        mae = mean_absolute_error(y[test], pred)

        fold_results.append({
            "mode": mode,
            "fold": fold,
            "MAE": mae
        })
        print(f"{mode}, fold {fold}: MAE = {mae:.2f} zl")

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))

    summary.append({
        "mode": mode,
        "MAE": mae,
        "RMSE": rmse
    })

out = Path("wyniki_boosting")
out.mkdir(exist_ok=True)

fold_df = pd.DataFrame(fold_results)
summary_df = pd.DataFrame(summary)
fold_df.to_csv(out / "fold_results.csv", index=False)
summary_df.to_csv(out / "summary.csv", index=False)

print("\nWyniki koncowe:")
print(summary_df.round(2).to_string(index=False))

#Porownanie dwoch metod
plt.figure(figsize=(6, 4))
plt.bar(summary_df["mode"], summary_df["MAE"])
plt.ylabel("Spatial CV MAE [zl]")
plt.title("Plain vs Ordered Boosting")
plt.tight_layout()
plt.savefig(out / "plain_vs_ordered.png", dpi=160)
plt.close()

# Wyniki na CV 5 folds
plt.figure(figsize=(7, 4))

for mode in modes:
    data = fold_df[fold_df["mode"] == mode]
    plt.plot(
        data["fold"],
        data["MAE"],
        marker="o",
        label=mode
    )

plt.xlabel("Numer foldu")
plt.ylabel("MAE [zl]")
plt.title("Porownanie wynikow na foldach")
plt.xticks([1, 2, 3, 4, 5])
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(out / "fold_comparison.png", dpi=160)
plt.close()