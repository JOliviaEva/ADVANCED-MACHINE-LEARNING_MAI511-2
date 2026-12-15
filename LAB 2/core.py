# lab 2 - model code
# data: births14 (openintro), 1000 US births from 2014
# target: baby birth weight in grams

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = Path(__file__).parent / "maternal_births.csv"
LBS_TO_G = 453.592
TARGET = "birth_weight_g"
LOW_BW_G = 2500  # low birth weight cut-off

NUMERIC = ["mage", "fage", "weeks", "visits", "gained"]
CATEGORICAL = ["mature", "premie", "sex", "habit", "marital", "whitemom"]
FEATURES = NUMERIC + CATEGORICAL

FEATURE_INFO = {
    "mage": "Mother's age (years)",
    "fage": "Father's age (years)",
    "weeks": "Gestation length (weeks)",
    "visits": "Number of prenatal hospital visits",
    "gained": "Weight gained by mother during pregnancy (lbs)",
    "mature": "Maternal age group (mature mom = 35+)",
    "premie": "Premature (<37 weeks) or full term",
    "sex": "Sex of the baby",
    "habit": "Mother's smoking habit",
    "marital": "Mother's marital status",
    "whitemom": "Mother's race (white / not white)",
}

LASSO_ALPHAS = np.logspace(-2, 3, 40)
RIDGE_ALPHAS = np.logspace(-3, 4, 40)
MODEL_COLORS = {"Linear": "#6d1b45", "Lasso": "#e83e8c", "Ridge": "#9b59b6"}


# data
def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in ["rownames"] if c in df.columns])


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    # lbs -> grams, drop lowbirthweight (it leaks the target)
    out = df.copy()
    out[TARGET] = (out["weight"] * LBS_TO_G).round(0)
    return out.drop(columns=["weight", "lowbirthweight"])


def explore(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "missing": df.isna().sum().rename("missing").to_frame()
        .assign(pct=lambda d: (d["missing"] / len(df) * 100).round(2)),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe().T,
        "describe_cat": df.describe(include="object").T,
    }


# preprocessing
def build_preprocessor(scale: bool = True, spline_weeks: bool = False,
                       knn_impute: bool = False, missing_flags: bool = False,
                       spline_all: bool = False) -> ColumnTransformer:
    # impute, one-hot encode, scale
    num_imputer = (KNNImputer(n_neighbors=7, add_indicator=missing_flags) if knn_impute
                   else SimpleImputer(strategy="median", add_indicator=missing_flags))
    num_steps = [("impute", num_imputer)]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    splined = NUMERIC if spline_all else (["weeks"] if spline_weeks else [])
    if spline_all:
        num_steps.append(("spline", SplineTransformer(n_knots=5, degree=3)))
        num_steps.append(("rescale", StandardScaler()))
    numeric = [c for c in NUMERIC if c not in splined or spline_all]

    transformers = [
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ]
    if spline_weeks and not spline_all:
        # weight vs weeks is a curve, not a line
        transformers.append(("weeks_spline", Pipeline([
            ("spline", SplineTransformer(n_knots=5, degree=3)),
            ("scale", StandardScaler()),
        ]), ["weeks"]))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed)


# models
def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def _coefs(pipe: Pipeline) -> pd.Series:
    names = pipe.named_steps["prep"].get_feature_names_out()
    return pd.Series(pipe.named_steps["model"].coef_, index=names)


def train_all(df: pd.DataFrame, test_size=0.2, seed=42, folds=5, scale=True,
              lasso_alphas=LASSO_ALPHAS, ridge_alphas=RIDGE_ALPHAS) -> dict:
    # linear baseline + lasso and ridge tuned with gridsearchcv
    X_train, X_test, y_train, y_test = split(df, test_size, seed)
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)

    def pipe(model):
        return Pipeline([("prep", build_preprocessor(scale=scale)), ("model", model)])

    out = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
           "models": {}, "preds": {}, "metrics": {}, "coefs": {}, "cv_curves": {}, "best_alpha": {}}

    # baseline
    lin = pipe(LinearRegression()).fit(X_train, y_train)
    out["models"]["Linear"] = lin

    # lasso and ridge
    for name, est, grid in [("Lasso", Lasso(max_iter=50_000), lasso_alphas),
                            ("Ridge", Ridge(), ridge_alphas)]:
        gs = GridSearchCV(pipe(est), {"model__alpha": grid}, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=-1,
                          return_train_score=True)
        gs.fit(X_train, y_train)
        out["models"][name] = gs.best_estimator_  # refit with best alpha
        out["best_alpha"][name] = gs.best_params_["model__alpha"]
        r = gs.cv_results_
        out["cv_curves"][name] = pd.DataFrame({
            "alpha": grid,
            "cv_rmse": -r["mean_test_score"], "cv_std": r["std_test_score"],
            "train_rmse": -r["mean_train_score"],
        })

    for name, m in out["models"].items():
        p = m.predict(X_test)
        out["preds"][name] = p
        out["metrics"][name] = metrics(y_test, p)
        out["coefs"][name] = _coefs(m)

    out["metrics_df"] = pd.DataFrame(out["metrics"]).T
    out["coef_df"] = pd.DataFrame(out["coefs"])
    out["zeroed"] = out["coef_df"].index[np.isclose(out["coef_df"]["Lasso"], 0)].tolist()
    return out


def coefficient_paths(df, model="Lasso", alphas=None, seed=42, test_size=0.2) -> pd.DataFrame:
    # coefficients for each alpha
    X_train, _, y_train, _ = split(df, test_size, seed)
    alphas = alphas if alphas is not None else (np.logspace(-1, 3, 40) if model == "Lasso"
                                                else np.logspace(-2, 5, 40))
    prep = build_preprocessor().fit(X_train)
    Xt = prep.transform(X_train)
    rows = []
    for a in alphas:
        est = (Lasso(alpha=a, max_iter=50_000) if model == "Lasso" else Ridge(alpha=a)).fit(Xt, y_train)
        rows.append(pd.Series(est.coef_, index=prep.get_feature_names_out(), name=a))
    return pd.DataFrame(rows).rename_axis("alpha").reset_index()


def unscaled_comparison(df, seed=42, test_size=0.2, folds=5) -> pd.DataFrame:
    # same models with and without scaling
    rows = []
    for scale in (True, False):
        r = train_all(df, test_size, seed, folds, scale=scale)
        for m in ("Lasso", "Ridge"):
            rows.append({"Scaling": "StandardScaler" if scale else "None", "Model": m,
                         "Best alpha": r["best_alpha"][m], **r["metrics"][m],
                         "Zero coefs": int(np.isclose(r["coefs"][m], 0).sum())})
    return pd.DataFrame(rows)


# self-learning
def adaptive_alpha_search(X_train, y_train, model="Lasso", rounds=4, points=9, folds=5, seed=42):
    # tries a wide alpha grid, then keeps zooming in around the best one
    cv = KFold(folds, shuffle=True, random_state=seed)
    lo, hi = (-3.0, 4.0)
    history, best = [], None
    for rnd in range(1, rounds + 1):
        grid = np.logspace(lo, hi, points)
        est = Lasso(max_iter=50_000) if model == "Lasso" else Ridge()
        gs = GridSearchCV(Pipeline([("prep", build_preprocessor()), ("model", est)]),
                          {"model__alpha": grid}, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_train, y_train)
        a = gs.best_params_["model__alpha"]
        for g, s in zip(grid, -gs.cv_results_["mean_test_score"]):
            history.append({"round": rnd, "alpha": g, "cv_rmse": s})
        best = (a, -gs.best_score_) if best is None or -gs.best_score_ < best[1] else best
        span = (hi - lo) / 4  # narrow the window
        lo, hi = np.log10(best[0]) - span, np.log10(best[0]) + span
    return pd.DataFrame(history), best


ENHANCEMENTS = {
    "spline_weeks": "Spline basis on gestation weeks (captures non-linear growth curve)",
    "missing_flags": "Missing-value indicator columns (missingness itself can be informative)",
    "knn_impute": "KNN imputation instead of median",
    "interactions": "Pairwise feature interactions (e.g. weeks x smoking)",
    "spline_all": "Spline basis on every numeric feature (mother's age, weight gain, visits...)",
    "huber": "Robust Huber loss + L2 penalty (down-weights extreme birth weights)",
    "log_target": "Log-transform the target",
    "elasticnet": "Switch to ElasticNet (blend of L1 + L2 penalties)",
}


def build_candidate(cfg: set) -> tuple[Pipeline | TransformedTargetRegressor, dict]:
    prep = build_preprocessor(spline_weeks="spline_weeks" in cfg, knn_impute="knn_impute" in cfg,
                              missing_flags="missing_flags" in cfg, spline_all="spline_all" in cfg)
    steps = [("prep", prep)]
    if "interactions" in cfg:
        steps += [("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
                  ("rescale", StandardScaler())]
    if "huber" in cfg:
        steps.append(("model", HuberRegressor(max_iter=2000)))
        grid = {"model__alpha": np.logspace(-4, 1, 6), "model__epsilon": [1.35, 1.75, 2.5]}
    elif "elasticnet" in cfg:
        steps.append(("model", ElasticNet(max_iter=50_000)))
        grid = {"model__alpha": np.logspace(-2, 2, 9), "model__l1_ratio": [0.1, 0.5, 0.9]}
    else:
        steps.append(("model", Lasso(max_iter=50_000)))
        grid = {"model__alpha": np.logspace(-1, 2.5, 10)}
    est = Pipeline(steps)
    if "log_target" in cfg:
        est = TransformedTargetRegressor(est, func=np.log, inverse_func=np.exp)
        grid = {f"regressor__{k}": v for k, v in grid.items()}
    return est, grid


def evaluate_candidate(cfg, X_train, y_train, folds=5, seed=42):
    est, grid = build_candidate(cfg)
    gs = GridSearchCV(est, grid, cv=KFold(folds, shuffle=True, random_state=seed),
                      scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_train, y_train)
    return -gs.best_score_, gs


def auto_improve(X_train, y_train, folds=5, seed=42, min_gain=1.0, progress=None):
    # greedy search: try each idea, keep the one that lowers cv error most, stop when nothing helps
    current = set()
    base_rmse, base_gs = evaluate_candidate(current, X_train, y_train, folds, seed)
    log = [{"step": 0, "tried": "baseline (Lasso)", "cv_rmse": base_rmse, "kept": True,
            "config": "baseline"}]
    best_rmse, best_gs = base_rmse, base_gs
    step = 0
    while True:
        step += 1
        trials = []
        for enh in [e for e in ENHANCEMENTS if e not in current]:
            rmse, gs = evaluate_candidate(current | {enh}, X_train, y_train, folds, seed)
            trials.append((rmse, enh, gs))
            if progress:
                progress(step, enh, rmse)
        if not trials:
            break
        trials.sort(key=lambda t: t[0])
        for rmse, enh, _ in trials:
            log.append({"step": step, "tried": enh, "cv_rmse": rmse,
                        "kept": False, "config": " + ".join(sorted(current | {enh}))})
        rmse, enh, gs = trials[0]
        if best_rmse - rmse > min_gain:
            current.add(enh)
            best_rmse, best_gs = rmse, gs
            log[-len(trials)]["kept"] = True
        else:
            break
    return pd.DataFrame(log), current, best_gs


def online_learning_curve(X_train, y_train, X_test, y_test, batch=40, epochs=3, seed=42):
    # sgd model trained batch by batch with partial_fit
    prep = build_preprocessor(spline_weeks=True).fit(X_train)
    Xtr, Xte = prep.transform(X_train), prep.transform(X_test)
    y_mu, y_sd = y_train.mean(), y_train.std()
    ytr = ((y_train - y_mu) / y_sd).to_numpy()
    sgd = SGDRegressor(penalty="l2", alpha=1e-3, learning_rate="invscaling", eta0=0.01, random_state=seed)
    rng = np.random.default_rng(seed)
    rows, seen = [], 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            sgd.partial_fit(Xtr[b], ytr[b])
            seen += len(b)
            pred = sgd.predict(Xte) * y_sd + y_mu
            rows.append({"records_seen": seen, "epoch": ep + 1,
                         "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred)))})
    return pd.DataFrame(rows), (prep, sgd, y_mu, y_sd)


if __name__ == "__main__":
    data = prepare(load_raw())
    info = explore(data)
    print("Shape:", info["shape"], "| duplicates:", info["duplicates"])
    print(info["missing"])
    res = train_all(data)
    print(res["metrics_df"].round(3))
    print("Best alpha:", res["best_alpha"])
    print("Lasso zeroed:", res["zeroed"])
    log, cfg, gs = auto_improve(res["X_train"], res["y_train"])
    print(log)
    print("Self-learned config:", cfg, "| test:",
          metrics(res["y_test"], gs.predict(res["X_test"])))
