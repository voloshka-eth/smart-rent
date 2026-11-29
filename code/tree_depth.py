"""Etap 2: jak głębokość drzew wpływa na wyniki CatBoost?
Plik uruchamiamy obok reproduce_comparison.py i rentals_v3.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from reproduce_comparison import CATS, BASE_NUM, GIS, make_x, median_city


OUT = Path("wyniki_tree_depth")
OUT.mkdir(exist_ok=True)

# Dane i podział taki jak w Etapie 1.
df = pd.read_csv("../data/rentals_v3.csv")
text_cols = sorted(c for c in df if c.startswith("txt_"))
features = CATS + BASE_NUM + text_cols + GIS
if len(text_cols) != 21 or len(features) != 49:
    raise ValueError("Sprawdź kolumny tekstowe i zestaw 49 cech.")

X = make_x(df, features)
y = df["price"].to_numpy(float)
groups = (df["city"].fillna("UNKNOWN").astype(str) + " | "
          + df["district"].fillna("UNKNOWN").astype(str))
folds = list(GroupKFold(n_splits=5).split(X, y, groups))

# Krótki test wzoru ordered TS z naszej prezentacji.
prices = [("Kraków", 2500), ("Wrocław", 3200),
          ("Kraków", 3500), ("Kraków", 4000)]
history, ts = {}, []
for city, price in prices:
    previous = history.get(city, [])
    ts.append((sum(previous) + 3000) / (len(previous) + 1))
    history.setdefault(city, []).append(price)
assert ts == [3000, 3000, 2750, 3000]
print("Ordered TS:", ts)

# Hipoteza zapisana przed eksperymentem: depth=6 będzie najlepszy.
# Zmieniamy wyłącznie głębokość. Pozostałe parametry są stałe.
scores = []
predictions = {}
base_predictions = np.zeros(len(df))
fold_numbers = np.zeros(len(df), dtype=int)

for depth in [2, 4, 6, 8, 10, 12]:
    oof = np.zeros(len(df))

    for fold_no, (train, test) in enumerate(folds, start=1):
        model = CatBoostRegressor(
            iterations=500,
            depth=depth,
            learning_rate=0.05,
            l2_leaf_reg=3,
            random_strength=1,
            loss_function="RMSE",
            eval_metric="MAE",
            random_seed=13,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )

        model.fit(X.iloc[train], y[train], cat_features=CATS,
                  eval_set=(X.iloc[test], y[test]), use_best_model=False)
        pred = np.maximum(0, model.predict(X.iloc[test]))
        oof[test] = pred
        mae = mean_absolute_error(y[test], pred)
        train_mae = mean_absolute_error(y[train], model.predict(X.iloc[train]))
        scores.append({"depth": depth, "fold": fold_no,
                       "train_MAE": train_mae, "test_MAE": mae})
        print(f"depth={depth}, fold={fold_no}, MAE={mae:.2f} zł")

        if depth == 6:
            fold_numbers[test] = fold_no
            base_predictions[test] = median_city(df, train, test)
            if fold_no == 1:
                curve = model.get_evals_result()
                plt.plot(curve["learn"]["MAE"], label="Train")
                plt.plot(curve["validation"]["MAE"], label="Validation")
                plt.xlabel("Liczba drzew")
                plt.ylabel("MAE [zł]")
                plt.title("CatBoost, depth=6, fold 1")
                plt.legend()
                plt.tight_layout()
                plt.savefig(OUT / "learning_curve.png", dpi=160)
                plt.show()

    predictions[depth] = oof

pd.DataFrame(scores).to_csv(OUT / "fold_results.csv", index=False)

# MAE obliczamy z wszystkich predykcji out-of-fold, nie ze średniej foldów.
results = []
for depth, pred in predictions.items():
    results.append({
        "depth": depth,
        "MAE": mean_absolute_error(y, pred),
        "train_MAE_mean": np.mean([s["train_MAE"] for s in scores
                                   if s["depth"] == depth]),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
    })
summary = pd.DataFrame(results)
summary.to_csv(OUT / "depth_results.csv", index=False)

plt.figure(figsize=(7,4))
plt.plot(summary["depth"], summary["MAE"], marker="o", color="tab:orange", linewidth=2)
plt.xlabel("Głębokość drzewa")
plt.ylabel("Spatial CV MAE [zł]")

plt.bar(summary["depth"].astype(str), summary["MAE"], alpha=0.6)
plt.title("Wpływ parametru depth")
plt.tight_layout()
plt.savefig(OUT / "depth_comparison.png", dpi=160)
plt.show()

baseline_mae = mean_absolute_error(y, base_predictions)
catboost_mae = summary.loc[summary.depth == 6, "MAE"].iloc[0]
pd.DataFrame([
    {"model": "Mediana ceny/m²", "MAE": baseline_mae},
    {"model": "CatBoost Full, depth=6", "MAE": catboost_mae},
]).to_csv(OUT / "model_comparison.csv", index=False)

# Z tych wierszy można wyjaśnić, skąd bierze się MAE.
details = df[["id", "city", "district", "price"]].copy()
details["fold"] = fold_numbers
details["prediction"] = predictions[6]
details["baseline_prediction"] = base_predictions
details["absolute_error"] = abs(details.price - details.prediction)
details.to_csv(OUT / "predictions.csv", index=False)
details.groupby("city").absolute_error.agg(["count", "mean"]).to_csv(
    OUT / "errors_by_city.csv"
)

best_depth = int(summary.loc[summary.MAE.idxmin(), "depth"])
check = pd.DataFrame([{
    "hipoteza": "depth=6 daje najniższy MAE",
    "wynik": f"najlepszy depth={best_depth}",
    "potwierdzona": best_depth == 6,
}])
check.to_csv(OUT / "hipoteza.csv", index=False)

print("\nWyniki Spatial 5-fold:")
print(summary.round(2).to_string(index=False))
print(f"Baseline MAE: {baseline_mae:.2f} zł")
print("Hipoteza potwierdzona:", best_depth == 6)
print("Pliki zapisane w folderze:", OUT)
