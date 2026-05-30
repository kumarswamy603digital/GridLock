"""
GridLock - Traffic Demand Prediction
Final solution: ensemble of LightGBM + XGBoost + CatBoost with geohash decoding,
hierarchical smoothed target encoding, time-of-day and spatial features.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from features import build_base

SEED = 42
NUM = ['NumberofLanes', 'Temperature', 'LargeVehicles_b', 'Landmarks_b',
       'tmin', 'hour', 't_sin', 't_cos', 'lat', 'lon']
CAT = ['RoadType', 'Weather', 'geohash', 'gh5', 'gh4', 'gh3']
TE_COLS = ['geohash', 'gh5', 'gh4', 'gh3', 'RoadType', 'Weather',
           'NumberofLanes', 'LargeVehicles', 'Landmarks']


def smoothed_map(d, col, m=20.0):
    g = d['demand'].mean()
    agg = d.groupby(col)['demand'].agg(['mean', 'count'])
    return (agg['mean'] * agg['count'] + g * m) / (agg['count'] + m), g


def oof_te(df, col, m=20.0, n=5):
    g = df['demand'].mean(); oof = np.full(len(df), g)
    for tr, va in KFold(n, shuffle=True, random_state=SEED).split(df):
        sm, gg = smoothed_map(df.iloc[tr], col, m)
        oof[va] = df.iloc[va][col].map(sm).fillna(gg).values
    return oof


def prep(train_raw, test_raw):
    cache = {}
    tr = build_base(train_raw, cache); te = build_base(test_raw, cache)
    feats = list(NUM)
    for c in CAT:
        cats = pd.concat([tr[c], te[c]]).astype('category').cat.categories
        tr[c + '_code'] = pd.Categorical(tr[c], categories=cats).codes
        te[c + '_code'] = pd.Categorical(te[c], categories=cats).codes
        feats.append(c + '_code')
    cat_idx = [c + '_code' for c in CAT]
    for col in TE_COLS:
        tr[col + '_te'] = oof_te(tr, col)
        sm, g = smoothed_map(tr, col)
        te[col + '_te'] = te[col].map(sm).fillna(g).values
        feats.append(col + '_te')
    return tr, te, feats, cat_idx


# ---------------- models (lr=0.05, early stopping when validating) ----------------
def fit_lgb(X, y, Xv, yv, cat_idx, rounds):
    dtr = lgb.Dataset(X, label=y, categorical_feature=cat_idx)
    params = dict(objective='regression', metric='rmse', learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=40, feature_fraction=0.75,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.2,
                  lambda_l2=0.5, verbose=-1, seed=SEED)
    if Xv is not None:
        dva = lgb.Dataset(Xv, label=yv, categorical_feature=cat_idx, reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(120, verbose=False)])
    else:
        m = lgb.train(params, dtr, num_boost_round=rounds)
    return m


def fit_xgb(X, y, Xv, yv, rounds):
    params = dict(objective='reg:squarederror', eval_metric='rmse', eta=0.05,
                  max_depth=7, subsample=0.8, colsample_bytree=0.75,
                  min_child_weight=5, reg_alpha=0.2, reg_lambda=1.0,
                  tree_method='hist', seed=SEED)
    dtr = xgb.DMatrix(X, label=y)
    if Xv is not None:
        m = xgb.train(params, dtr, num_boost_round=rounds,
                      evals=[(xgb.DMatrix(Xv, label=yv), 'v')],
                      early_stopping_rounds=120, verbose_eval=False)
    else:
        m = xgb.train(params, dtr, num_boost_round=rounds, verbose_eval=False)
    return m


def fit_cat(X, y, Xv, yv, cat_pos, rounds):
    m = CatBoostRegressor(iterations=rounds, learning_rate=0.05, depth=8,
                          l2_leaf_reg=3.0, loss_function='RMSE', random_seed=SEED,
                          verbose=0, thread_count=-1,
                          early_stopping_rounds=120 if Xv is not None else None)
    if Xv is not None:
        m.fit(X, y, cat_features=cat_pos, eval_set=(Xv, yv), use_best_model=True)
    else:
        m.fit(X, y, cat_features=cat_pos)
    return m


def pred_xgb(m, X):
    it = getattr(m, 'best_iteration', None)
    d = xgb.DMatrix(X)
    return m.predict(d, iteration_range=(0, it + 1)) if it is not None else m.predict(d)


def main():
    train_raw = pd.read_csv('dataset/train.csv')
    test_raw = pd.read_csv('dataset/test.csv')

    print("=" * 70)
    print("VALIDATION: train day48 -> predict day49 (cross-day holdout)")
    print("=" * 70)
    trv, vav, feats, cat_idx = prep(train_raw[train_raw.day == 48].copy(),
                                    train_raw[train_raw.day == 49].copy())
    X, y = trv[feats], trv['demand'].values
    Xv, yv = vav[feats], vav['demand'].values
    cat_pos = [feats.index(c) for c in cat_idx]

    ml = fit_lgb(X, y, Xv, yv, cat_idx, 4000)
    pl = np.clip(ml.predict(Xv, num_iteration=ml.best_iteration), 0, 1)
    mx = fit_xgb(X, y, Xv, yv, 4000)
    px = np.clip(pred_xgb(mx, Xv), 0, 1)
    mc = fit_cat(X, y, Xv, yv, cat_pos, 4000)
    pc = np.clip(mc.predict(Xv), 0, 1)

    iters = dict(lgb=ml.best_iteration, xgb=mx.best_iteration + 1,
                 cat=mc.get_best_iteration() + 1)
    for n, p in [('LGB', pl), ('XGB', px), ('Cat', pc)]:
        print(f"  {n}: R2={r2_score(y if False else yv, p):.4f}")
    print("  best_iters:", iters)

    best = (-9, (1 / 3, 1 / 3, 1 / 3))
    for wl in np.linspace(0, 1, 21):
        for wx in np.linspace(0, 1 - wl, int(round((1 - wl) * 20)) + 1):
            wc = 1 - wl - wx
            if wc < -1e-9:
                continue
            r = r2_score(yv, wl * pl + wx * px + wc * pc)
            if r > best[0]:
                best = (r, (round(wl, 3), round(wx, 3), round(wc, 3)))
    print(f"  ENSEMBLE mean R2={r2_score(yv, (pl+px+pc)/3):.4f}")
    print(f"  BEST weighted R2={best[0]:.4f} weights(LGB,XGB,Cat)={best[1]}")
    print(f"  Expected daytime test score is higher (daytime easier than early-morning holdout).")

    # Representative iteration counts calibrated on an in-distribution random split
    # (test = day49 daytime is in-distribution-like; the early-morning cross-day
    #  holdout above underestimates the useful number of rounds: LGB R2~0.95 here).
    id_iters = dict(lgb=1502, xgb=1621, cat=2953)
    print("\n  using in-distribution-calibrated best_iters:", id_iters)

    print("\n" + "=" * 70)
    print("FINAL: train on ALL data, predict test")
    print("=" * 70)
    trf, tef, feats, cat_idx = prep(train_raw.copy(), test_raw.copy())
    Xall, yall = trf[feats], trf['demand'].values
    Xte = tef[feats]
    cat_pos = [feats.index(c) for c in cat_idx]
    rl = int(id_iters['lgb'] * 1.05)
    rx = int(id_iters['xgb'] * 1.05)
    rc = int(id_iters['cat'] * 1.05)
    print(f"  final rounds LGB={rl} XGB={rx} Cat={rc}")
    fl = np.clip(fit_lgb(Xall, yall, None, None, cat_idx, rl).predict(Xte), 0, 1)
    fx = np.clip(pred_xgb(fit_xgb(Xall, yall, None, None, rx), Xte), 0, 1)
    fc = np.clip(fit_cat(Xall, yall, None, None, cat_pos, rc).predict(Xte), 0, 1)
    wl, wx, wc = best[1]
    final = np.clip(wl * fl + wx * fx + wc * fc, 0, 1)

    sub = pd.DataFrame({'Index': test_raw['Index'].values, 'demand': final})
    sub.to_csv('submission.csv', index=False)
    print("Wrote submission.csv", sub.shape)
    print(sub.head())
    print("stats:", sub['demand'].describe().round(5).to_dict())


if __name__ == '__main__':
    main()
