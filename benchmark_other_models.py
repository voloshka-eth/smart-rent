from pathlib import Path
import time
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from reproduce_comparison import CATS, BASE_NUM, GIS, FORBIDDEN, make_x

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / 'rentals_v3.csv'
OUT = ROOT / 'benchmarks'

CONFIGS = {
    'random_forest': lambda: RandomForestRegressor(
        n_estimators=200, max_depth=18, min_samples_leaf=2,
        max_features=0.85, n_jobs=4, random_state=42
    ),
    'extra_trees': lambda: ExtraTreesRegressor(
        n_estimators=200, max_depth=18, min_samples_leaf=2,
        max_features=0.85, n_jobs=4, random_state=42
    ),
    'hist_gradient_boosting': lambda: HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=3, early_stopping=True,
        validation_fraction=0.12, random_state=42
    )
}


def metric(y, pred):
    return {
        'MAE_PLN': float(mean_absolute_error(y, pred)),
        'RMSE_PLN': float(np.sqrt(mean_squared_error(y, pred))),
        'R2': float(r2_score(y, pred))
    }


def run():
    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT, low_memory=False)
    text_cols = sorted(c for c in df if c.startswith('txt_'))
    cols = CATS + BASE_NUM + text_cols + GIS

    assert (
        len(df) == 9752
        and len(cols) == 49
        and not set(cols).intersection(FORBIDDEN)
    ), 'Unexpected data'

    x = make_x(df, cols)
    y = df.price.to_numpy(float)

    groups = (
        df.city.astype('string').fillna('UNKNOWN')
        + ' | '
        + df.district.astype('string').fillna('UNKNOWN')
    ).to_numpy()

    nums = [c for c in cols if c not in CATS]

    fold_results = []
    predictions = []
    start = time.time()

    for mode in ['spatial', 'random']:
        if mode == 'spatial':
            splits = GroupKFold(n_splits=5).split(x, y, groups)
        else:
            splits = KFold(
                n_splits=5, shuffle=True, random_state=42
            ).split(x, y)

        for k, (tr, te) in enumerate(splits, 1):
            if mode == 'spatial':
                assert set(groups[tr]).isdisjoint(groups[te])

            for name, create_model in CONFIGS.items():
                t = time.time()

                prep = ColumnTransformer([
                    ('nums', SimpleImputer(
                        strategy='median', keep_empty_features=True
                    ), nums),
                    ('cats', OneHotEncoder(
                        handle_unknown='ignore', sparse_output=False
                    ), CATS)
                ])

                model = Pipeline([
                    ('pre', prep),
                    ('model', create_model())
                ])

                model.fit(x.iloc[tr], y[tr])
                pred = np.maximum(model.predict(x.iloc[te]), 0)

                results = metric(y[te], pred)

                fold_results.append({
                    'validation': mode,
                    'fold': k,
                    'model': name,
                    'n': len(te),
                    **results
                })

                predictions.append(pd.DataFrame({
                    'validation': mode,
                    'fold': k,
                    'model': name,
                    'id': df.id.iloc[te].to_numpy(),
                    'price': y[te],
                    'prediction': pred
                }))

                print(
                    f'{mode:7} fold={k} {name:23} '
                    f'MAE={results["MAE_PLN"]:8.2f} '
                    f'RMSE={results["RMSE_PLN"]:8.2f} '
                    f'time={time.time() - t:.1f}s',
                    flush=True
                )

    pred_df = pd.concat(predictions, ignore_index=True)
    folds_df = pd.DataFrame(fold_results)

    pred_df.to_csv(OUT / 'predictions_oof.csv', index=False)
    folds_df.to_csv(OUT / 'fold_metrics.csv', index=False)

    summary = pd.DataFrame([
        {
            'validation': mode,
            'model': name,
            'n': len(data),
            **metric(data.price, data.prediction)
        }
        for (mode, name), data in pred_df.groupby(
            ['validation', 'model']
        )
    ])

    summary.to_csv(OUT / 'summary.csv', index=False)

    metadata = {
        'input': str(INPUT),
        'sha256': hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        'n': len(df),
        'n_features': len(cols),
        'split': 'GroupKFold by city | district / KFold(shuffle=True,random_state=42)',
        'seed': 42,
        'configs': {
            'random_forest': {
                'n_estimators': 200,
                'max_depth': 18,
                'min_samples_leaf': 2,
                'max_features': 0.85
            },
            'extra_trees': {
                'n_estimators': 200,
                'max_depth': 18,
                'min_samples_leaf': 2,
                'max_features': 0.85
            },
            'hist_gradient_boosting': {
                'max_iter': 300,
                'learning_rate': 0.06,
                'max_leaf_nodes': 31,
                'l2_regularization': 3,
                'early_stopping': True
            }
        },
        'runtime_s': round(time.time() - start, 2)
    }

    (OUT / 'metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding='utf8'
    )

    print('\nRESULTS\n', summary.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    run()
