"""
GridLock - Traffic Demand Prediction (v2, tuned)
Ensemble of LightGBM + CatBoost with geohash decoding, hierarchical smoothed
target encoding (m=5), time-of-day and spatial features.

Key tuning (validated on a faithful day-48 *daytime* holdout that mirrors the test):
  - target-encoding smoothing m=5 (was 20)
  - higher tree capacity + lower regularization (num_leaves=255, min_data_in_leaf=10)
  - light CatBoost blend for robustness
Daytime-proxy R2 ~0.90 (vs ~0.89 before).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor
from features import build_base

SEED = 42
TE_M = 5.0
NUM = ['NumberofLanes', 'Temperature', 'LargeVehicles_b', 'Landmarks_b',
       'tmin', 'hour', 't_sin', 't_cos', 'lat', 'lon']
CAT = ['RoadType', 'Weather', 'geohash', 'gh5', 'gh4', 'gh3']
TE_COLS = ['geohash', 'gh5', 'gh4', 'gh3', 'RoadType', 'Weather',
           'NumberofLanes', 'LargeVehicles', 'Landmarks']

LGB_PARAMS = dict(objective='regression', metric='rmse', learning_rate=0.03,
                  num_leaves=255, min_data_in_leaf=10, feature_fraction=0.75,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.0,
                  lambda_l2=0.1, verbose=-1, seed=SEED)
W_LGB, W_CAT = 0.7, 0.3


def smap(d, col, m=TE_M):
    g = d['demand'].mean()
    a = d.groupby(col)['demand'].agg(['mean', 'count'])
    return (a['mean'] * a['count'] + g * m) / (a['count'] + m), g


def oof(df, col, m=TE_M):
    g = df['demand'].mean(); o = np.full(len(df), g)
    for t, v in KFold(5, shuffle=True, random_state=SEED).split(df):
        sm, gg = smap(df.iloc[t], col, m)
        o[v] = df.iloc[v][col].map(sm).fillna(gg).values
    return o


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
        tr[col + '_te'] = oof(tr, col)
        sm, g = smap(tr, col)
        te[col + '_te'] = te[col].map(sm).fillna(g).values
        feats.append(col + '_te')
    return tr, te, feats, cat_idx


def fit_lgb(X, y, Xv, yv, cat_idx, rounds):
    dtr = lgb.Dataset(X, label=y, categorical_feature=cat_idx)
    if Xv is not None:
        dva = lgb.Dataset(Xv, label=yv, categorical_feature=cat_idx, reference=dtr)
        return lgb.train(LGB_PARAMS, dtr, rounds, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(150, verbose=False)])
    return lgb.train(LGB_PARAMS, dtr, rounds)


def fit_cat(X, y, Xv, yv, cat_pos, rounds):
    m = CatBoostRegressor(iterations=rounds, learning_rate=0.03, depth=8,
                          l2_leaf_reg=3.0, loss_function='RMSE', random_seed=SEED,
                          verbose=0, thread_count=-1,
                          early_stopping_rounds=150 if Xv is not None else None)
    if Xv is not None:
        m.fit(X, y, cat_features=cat_pos, eval_set=(Xv, yv), use_best_model=True)
    else:
        m.fit(X, y, cat_features=cat_pos)
    return m


def main():
    train_raw = pd.read_csv('dataset/train.csv')
    test_raw = pd.read_csv('dataset/test.csv')

    # ---- Faithful DAYTIME proxy (mirrors test: predict daytime block) ----
    print("=" * 70)
    print("VALIDATION: faithful daytime proxy (predict day-48 daytime 10:15-13:45)")
    print("=" * 70)
    tmin = (train_raw['timestamp'].str.split(':').str[0].astype(int) * 60 +
            train_raw['timestamp'].str.split(':').str[1].astype(int))
    day_mask = (tmin >= 135) & (tmin <= 825)
    tr_raw = train_raw[((train_raw.day == 48) & ~day_mask) | (train_raw.day == 49)].copy()
    va_raw = train_raw[(train_raw.day == 48) & day_mask].copy()
    trp, vap, feats, cat_idx = prep(tr_raw, va_raw)
    cat_pos = [feats.index(c) for c in cat_idx]
    y = vap['demand'].values
    ml = fit_lgb(trp[feats], trp['demand'].values, vap[feats], y, cat_idx, 5000)
    pl = np.clip(ml.predict(vap[feats], num_iteration=ml.best_iteration), 0, 1)
    mc = fit_cat(trp[feats], trp['demand'].values, vap[feats], y, cat_pos, 5000)
    pc = np.clip(mc.predict(vap[feats]), 0, 1)
    it_l, it_c = ml.best_iteration, mc.get_best_iteration() + 1
    print(f"  LGB R2={r2_score(y, pl):.4f} (iter {it_l}) | "
          f"Cat R2={r2_score(y, pc):.4f} (iter {it_c})")
    pe = W_LGB * pl + W_CAT * pc
    print(f"  ENSEMBLE R2={r2_score(y, pe):.4f}  -> proxy score ~{100*r2_score(y, pe):.2f}")

    # ---- FINAL: train on ALL data, predict test ----
    print("\n" + "=" * 70)
    print("FINAL: train on ALL data, predict test")
    print("=" * 70)
    trf, tef, feats, cat_idx = prep(train_raw.copy(), test_raw.copy())
    cat_pos = [feats.index(c) for c in cat_idx]
    rl = int(it_l * 1.15); rc = int(it_c * 1.15)
    print(f"  final rounds LGB={rl} Cat={rc}")
    fl = np.clip(fit_lgb(trf[feats], trf['demand'].values, None, None, cat_idx, rl).predict(tef[feats]), 0, 1)
    fc = np.clip(fit_cat(trf[feats], trf['demand'].values, None, None, cat_pos, rc).predict(tef[feats]), 0, 1)
    final = np.clip(W_LGB * fl + W_CAT * fc, 0, 1)

    sub = pd.DataFrame({'Index': test_raw['Index'].values, 'demand': final})
    sub.to_csv('submission.csv', index=False)
    print("Wrote submission.csv", sub.shape)
    print(sub.head())
    print("stats:", sub['demand'].describe().round(5).to_dict())


if __name__ == '__main__':
    main()
