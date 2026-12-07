# lab 3 - feature selection & reduction
# run: streamlit run olivia_534_lab3.py

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.feature_selection import VarianceThreshold, SequentialFeatureSelector
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Lab 3 - Feature Selection", layout="wide")
HERE = Path(__file__).parent


# data
@st.cache_data
def load_raw(task):
    if task == "Regression":
        return pd.read_csv(HERE / "auto_mpg.csv")
    return pd.read_csv(HERE / "titanic.csv")


def preprocess(task):
    df = load_raw(task).copy()
    if task == "Regression":
        df = df.drop(columns=["name"])
        df = pd.get_dummies(df, columns=["origin"], drop_first=True, dtype=int)
        return df.drop(columns="mpg"), df["mpg"]
    # duplicate cols + deck (mostly empty)
    df = df.drop(columns=["alive", "class", "embark_town", "deck"])
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    df["sex"] = (df["sex"] == "male").astype(int)
    df["adult_male"] = df["adult_male"].astype(int)
    df["alone"] = df["alone"].astype(int)
    df = pd.get_dummies(df, columns=["who", "embarked"], drop_first=True, dtype=int)
    return df.drop(columns="survived"), df["survived"]


def base_model(task):
    return LinearRegression() if task == "Regression" else LogisticRegression(max_iter=1000)


def get_cv(task, k=5):
    if task == "Regression":
        return KFold(k, shuffle=True, random_state=42)
    return StratifiedKFold(k, shuffle=True, random_state=42)


def scoring(task):
    return "r2" if task == "Regression" else "accuracy"


@st.cache_data
def split_scale(task):
    X, y = preprocess(task)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None if task == "Regression" else y)
    med = X_train.median()  # no test leak
    X_train, X_test = X_train.fillna(med), X_test.fillna(med)
    sc = StandardScaler().fit(X_train)
    X_train_s = pd.DataFrame(sc.transform(X_train), columns=X.columns, index=X_train.index)
    X_test_s = pd.DataFrame(sc.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train, X_test, X_train_s, X_test_s, y_train, y_test


# feature selection
def low_variance(X_train, threshold):
    # scale to 0-1 first so variances are comparable
    vt = VarianceThreshold(threshold).fit(MinMaxScaler().fit_transform(X_train))
    return list(X_train.columns[vt.get_support()]), pd.Series(vt.variances_, index=X_train.columns)


def high_correlation(X_train, threshold):
    corr = X_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))  # each pair once
    drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    return [c for c in X_train.columns if c not in drop], drop


def factor_analysis(X_train_s, X_test_s):
    n = int((np.linalg.eigvalsh(np.corrcoef(X_train_s.T)) > 1).sum())  # kaiser rule
    fa = FactorAnalysis(n_components=n, rotation="varimax", random_state=42).fit(X_train_s)
    cols = [f"Factor{i+1}" for i in range(n)]
    tr = pd.DataFrame(fa.transform(X_train_s), columns=cols, index=X_train_s.index)
    te = pd.DataFrame(fa.transform(X_test_s), columns=cols, index=X_test_s.index)
    return tr, te, pd.DataFrame(fa.components_.T, index=X_train_s.columns, columns=cols)


@st.cache_data
def sequential(task, k, direction):
    _, _, X_train_s, _, y_train, _ = split_scale(task)
    sfs = SequentialFeatureSelector(base_model(task), n_features_to_select=k, direction=direction,
                                    cv=get_cv(task), scoring=scoring(task)).fit(X_train_s, y_train)
    return list(X_train_s.columns[sfs.get_support()])


@st.cache_data
def feature_sets(task, var_th, corr_th, k):
    X_train, _, Xtr, Xte, _, _ = split_scale(task)
    lv, _ = low_variance(X_train, var_th)
    hc, _ = high_correlation(X_train, corr_th)
    fa_tr, fa_te, _ = factor_analysis(Xtr, Xte)
    be, fs = sequential(task, k, "backward"), sequential(task, k, "forward")
    return {
        "All features": (Xtr, Xte),
        "Low Variance": (Xtr[lv], Xte[lv]),
        "High Correlation": (Xtr[hc], Xte[hc]),
        "Factor Analysis": (fa_tr, fa_te),
        "Backward Elim.": (Xtr[be], Xte[be]),
        "Forward Sel.": (Xtr[fs], Xte[fs]),
    }


# evaluation
def evaluate(task, X_train, X_test, y_train, y_test, folds):
    model = base_model(task).fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = cross_val_score(base_model(task), X_train, y_train, cv=get_cv(task, folds), scoring=scoring(task))
    res = {"# features": X_train.shape[1], "CV mean": cv.mean(), "CV std": cv.std()}
    if task == "Regression":
        res.update({"Test MAE": mean_absolute_error(y_test, pred),
                    "Test RMSE": np.sqrt(mean_squared_error(y_test, pred)), "Test R2": r2_score(y_test, pred)})
    else:
        res.update({"Test Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                    "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])})
    return res


@st.cache_data
def results_table(task, var_th, corr_th, k, folds):
    *_, y_train, y_test = split_scale(task)
    sets = feature_sets(task, var_th, corr_th, k)
    return pd.DataFrame({m: evaluate(task, a, b, y_train, y_test, folds) for m, (a, b) in sets.items()}).T


# gradient descent from scratch
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def get_loss(X, y, w, b, kind):
    if kind == "linear":
        return ((X @ w + b - y) ** 2).mean() / 2
    p = np.clip(sigmoid(X @ w + b), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def gradient_descent(X, y, kind="linear", lr=0.01, iters=1000):
    X, y = np.asarray(X, float), np.asarray(y, float)
    w, b, losses = np.zeros(X.shape[1]), 0.0, []
    for _ in range(iters):
        err = (X @ w + b if kind == "linear" else sigmoid(X @ w + b)) - y
        w -= lr * X.T @ err / len(y)
        b -= lr * err.mean()
        losses.append(get_loss(X, y, w, b, kind))
        if not np.isfinite(losses[-1]) or losses[-1] > 1e10:  # blew up
            break
    return w, b, losses


def gd_adaptive(X, y, kind="linear", lr=1.0, iters=3000):
    # good step: lr +5%, bad step: undo + halve lr
    X, y = np.asarray(X, float), np.asarray(y, float)
    w, b = np.zeros(X.shape[1]), 0.0
    losses, lr_hist = [get_loss(X, y, w, b, kind)], []
    for _ in range(iters):
        err = (X @ w + b if kind == "linear" else sigmoid(X @ w + b)) - y
        nw, nb = w - lr * X.T @ err / len(y), b - lr * err.mean()
        nl = get_loss(X, y, nw, nb, kind)
        if nl < losses[-1]:
            w, b, lr = nw, nb, lr * 1.05
            losses.append(nl)
        else:
            lr *= 0.5
            losses.append(losses[-1])
        lr_hist.append(lr)
        if len(losses) > 2 and 0 < losses[-2] - losses[-1] < 1e-6:
            break
    return w, b, losses, lr_hist


def converged_at(losses, tol=1e-6):
    if not np.isfinite(losses[-1]) or losses[-1] > 1e10:
        return "diverged"
    for i in range(1, len(losses)):
        if abs(losses[i - 1] - losses[i]) < tol:
            return i
    return "not yet"


def gd_score(X, y, w, b, kind):
    X = np.asarray(X, float)
    if kind == "linear":
        return r2_score(y, X @ w + b)
    return accuracy_score(y, (sigmoid(X @ w + b) >= 0.5).astype(int))


# self-learning auto improver
def make_model(task, cfg):
    steps = []
    if cfg.get("poly"):
        steps += [("poly", PolynomialFeatures(cfg["poly"], include_bias=False)), ("sc", StandardScaler())]
    if task == "Regression":
        model = Ridge(alpha=cfg.get("alpha", 1e-6))
        if cfg.get("log_y"):
            model = TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)
    else:
        model = LogisticRegression(C=cfg.get("C", 1.0), class_weight=cfg.get("weight"), max_iter=3000)
    return Pipeline(steps + [("model", model)])


IDEAS = {
    "Regression": [{"poly": 2}, {"poly": 3}, {"log_y": True}, {"alpha": 0.1}, {"alpha": 1}, {"alpha": 10}],
    "Classification": [{"poly": 2}, {"C": 0.1}, {"C": 0.3}, {"C": 3}, {"weight": "balanced"}],
}


@st.cache_data
def auto_improve(task, var_th, corr_th, k):
    *_, y_train, y_test = split_scale(task)
    sets = feature_sets(task, var_th, corr_th, k)
    cv = get_cv(task)

    def score(cfg):
        return cross_val_score(make_model(task, cfg), sets[cfg["set"]][0], y_train, cv=cv, scoring=scoring(task)).mean()

    scores = {s: score({"set": s}) for s in sets}
    cfg = {"set": max(scores, key=scores.get)}
    best = scores[cfg["set"]]
    log = [{"step": "baseline (all features)", "CV": scores["All features"], "result": "-"},
           {"step": f"pick best feature set -> {cfg['set']}", "CV": best, "result": "KEEP"}]
    for idea in IDEAS[task]:
        s = score({**cfg, **idea})
        keep = s > best + 1e-4  # only keep real gains
        log.append({"step": f"try {idea}", "CV": s, "result": "KEEP" if keep else "skip"})
        if keep:
            cfg, best = {**cfg, **idea}, s
    Xtr, Xte = sets[cfg["set"]]
    pred = make_model(task, cfg).fit(Xtr, y_train).predict(Xte)
    test = r2_score(y_test, pred) if task == "Regression" else accuracy_score(y_test, pred)
    std = cross_val_score(make_model(task, cfg), Xtr, y_train, cv=cv, scoring=scoring(task)).std()
    return pd.DataFrame(log), cfg, best, std, test, Xtr.shape[1]


@st.cache_data
def run_grid(task):
    _, _, Xtr, Xte, ytr, yte = split_scale(task)
    if task == "Regression":
        est = Pipeline([("poly", PolynomialFeatures(include_bias=False)), ("sc", StandardScaler()), ("model", Ridge())])
        grid = {"poly__degree": [1, 2, 3], "model__alpha": [0.01, 0.1, 1, 10, 100]}
    else:
        est = Pipeline([("poly", PolynomialFeatures(include_bias=False)), ("sc", StandardScaler()),
                        ("model", LogisticRegression(solver="liblinear", max_iter=2000))])
        grid = {"poly__degree": [1, 2], "model__C": [0.01, 0.1, 1, 10, 100], "model__penalty": ["l1", "l2"]}
    gs = GridSearchCV(est, grid, cv=get_cv(task), scoring=scoring(task), n_jobs=-1).fit(Xtr, ytr)
    pred = gs.predict(Xte)
    test = r2_score(yte, pred) if task == "Regression" else accuracy_score(yte, pred)
    top = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")[["params", "mean_test_score", "std_test_score"]].head(10)
    return gs.best_params_, gs.best_score_, gs.cv_results_["std_test_score"][gs.best_index_], test, top, Xtr.shape[1]


# sidebar
st.sidebar.title("Lab 3")
task = st.sidebar.radio("Task", ["Regression", "Classification"],
                        format_func=lambda t: "Linear Regression (Auto MPG)" if t == "Regression" else "Logistic Regression (Titanic)")
step = st.sidebar.radio("Step", ["1. Data", "2. Preprocessing", "3. Feature Selection", "4. Models & CV",
                                 "5. Gradient Descent", "6. GridSearchCV", "7. Self-Learning", "8. Comparison"])
st.sidebar.markdown("---")
st.sidebar.caption("Feature selection settings")
var_th = st.sidebar.slider("Low variance threshold", 0.0, 0.1, 0.03, 0.005)
corr_th = st.sidebar.slider("High correlation threshold", 0.5, 0.95, 0.8, 0.05)
n_feat = split_scale(task)[2].shape[1]
k = st.sidebar.slider("Features to keep (backward / forward)", 1, n_feat - 1, n_feat // 2)

X_train, X_test, X_train_s, X_test_s, y_train, y_test = split_scale(task)
kind = "linear" if task == "Regression" else "logistic"
target = "mpg" if task == "Regression" else "survived"
metric_name = "R²" if task == "Regression" else "Accuracy"

st.title("Feature Selection & Reduction")
st.caption(f"{'Linear Regression on Auto MPG (predict mpg)' if task == 'Regression' else 'Logistic Regression on Titanic (predict survived)'}")


if step == "1. Data":
    raw = load_raw(task)
    st.subheader("Raw data")
    c1, c2 = st.columns(2)
    c1.metric("Instances", raw.shape[0])
    c2.metric("Columns (incl. target)", raw.shape[1])
    st.dataframe(raw.head(10))
    miss = raw.isnull().sum()
    st.markdown("**Missing values**")
    st.dataframe(miss[miss > 0].rename("missing").to_frame())
    fig, ax = plt.subplots(figsize=(6, 3))
    if task == "Regression":
        ax.hist(raw[target], bins=25, color="teal", edgecolor="white")
    else:
        raw[target].value_counts().plot(kind="bar", ax=ax, color=["indianred", "seagreen"])
    ax.set_title(f"Target: {target}")
    st.pyplot(fig)

elif step == "2. Preprocessing":
    st.subheader("What was done")
    if task == "Regression":
        st.markdown("- dropped `name` (just an id)\n- `horsepower` missing -> train median\n- one-hot encoded `origin`")
    else:
        st.markdown("- dropped `alive`, `class`, `embark_town` (duplicates / leak) and `deck` (77% missing)\n"
                    "- `age` missing -> train median, `embarked` -> mode\n- encoded `sex`, `who`, `embarked`, bool columns -> 0/1")
    st.markdown("- 80/20 train-test split, then StandardScaler (fit on train only)")
    X, _ = preprocess(task)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Instances", len(X))
    c2.metric("Features", X.shape[1])
    c3.metric("Train", len(X_train))
    c4.metric("Test", len(X_test))
    st.markdown("**Scaled training data**")
    st.dataframe(X_train_s.head())
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(X_train.corr(), annot=True, fmt=".1f", cmap="coolwarm", ax=ax, cbar=False, annot_kws={"size": 7})
    ax.set_title("Feature correlation")
    st.pyplot(fig)

elif step == "3. Feature Selection":
    sets = feature_sets(task, var_th, corr_th, k)
    cols = list(X_train.columns)

    st.subheader("Low Variance Filter")
    kept, var = low_variance(X_train, var_th)
    st.bar_chart(var.sort_values())
    st.write("Removed:", [c for c in cols if c not in kept] or "nothing")

    st.subheader("High Correlation Filter")
    _, drop = high_correlation(X_train, corr_th)
    st.write("Removed:", drop or "nothing")

    st.subheader("Factor Analysis")
    _, _, load = factor_analysis(X_train_s, X_test_s)
    st.write(f"{load.shape[1]} factors (eigenvalue > 1)")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(load, annot=True, fmt=".2f", cmap="PiYG", center=0, ax=ax, cbar=False)
    st.pyplot(fig)

    st.subheader("Backward Elimination / Forward Selection")
    st.write("Backward:", list(sets["Backward Elim."][0].columns))
    st.write("Forward:", list(sets["Forward Sel."][0].columns))

    st.subheader("Summary")
    st.dataframe(pd.DataFrame({m: {"# features": s[0].shape[1], "features kept": ", ".join(s[0].columns)}
                               for m, s in sets.items()}).T, use_container_width=True)

elif step == "4. Models & CV":
    folds = st.slider("k (number of folds)", 3, 10, 5)
    with st.spinner("training..."):
        res = results_table(task, var_th, corr_th, k, folds)
    st.dataframe(res.style.format("{:.4f}"), use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(res.index, res["CV mean"], yerr=res["CV std"], capsize=4, color="steelblue")
    ax.set_ylim(res["CV mean"].min() - 0.1, 1)
    ax.set_title(f"{folds}-fold CV {metric_name} (mean ± std)")
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    best = res["CV mean"].idxmax()
    st.success(f"Best CV: **{best}** with {int(res.loc[best, '# features'])} features ({res.loc[best, 'CV mean']:.4f})")

elif step == "5. Gradient Descent":
    sets = feature_sets(task, var_th, corr_th, k)
    fs = st.selectbox("Feature set", list(sets))
    Xtr, Xte = sets[fs]
    c1, c2 = st.columns(2)
    lr = c1.select_slider("Learning rate", [0.0001, 0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0], value=0.1)
    iters = c2.slider("Iterations", 10, 5000, 1000, 10)
    w, b, losses = gradient_descent(Xtr, y_train, kind, lr, iters)
    conv = converged_at(losses)
    c1, c2, c3 = st.columns(3)
    c1.metric("Converged at", conv)
    c2.metric("Final loss", f"{losses[-1]:.4g}")
    c3.metric(f"Test {metric_name}", f"{gd_score(Xte, y_test, w, b, kind):.4f}" if conv != "diverged" else "-")
    if conv == "diverged":
        st.error("Loss exploded - learning rate is too big.")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(losses)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    st.pyplot(fig)

    st.markdown("**Compare learning rates (3000 iterations)**")
    rows = []
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for l in [0.001, 0.01, 0.1, 0.5, 1.0]:
        w, b, ls = gradient_descent(Xtr, y_train, kind, l, 3000)
        c = converged_at(ls)
        rows.append({"lr": l, "converged at": str(c), "final loss": ls[-1]})
        if c != "diverged":
            ax.plot(ls, label=f"lr={l}")
    ax.set_yscale("log")
    ax.legend()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(rows), hide_index=True)

elif step == "6. GridSearchCV":
    st.markdown("Regression: Ridge + PolynomialFeatures (`degree`, `alpha`)  \n"
                "Classification: LogisticRegression + PolynomialFeatures (`degree`, `C`, `penalty`)")
    with st.spinner("searching..."):
        params, cv_mean, cv_std, test, top, _ = run_grid(task)
    c1, c2, c3 = st.columns(3)
    c1.metric("Best CV", f"{cv_mean:.4f}")
    c2.metric("CV std", f"{cv_std:.4f}")
    c3.metric(f"Test {metric_name}", f"{test:.4f}")
    st.write("Best parameters:", params)
    st.markdown("**Top 10 combinations**")
    st.dataframe(top.astype({"params": str}), hide_index=True, use_container_width=True)

elif step == "7. Self-Learning":
    st.subheader("(a) Adaptive learning rate")
    st.caption("If loss drops, lr grows 5%. If loss goes up, the step is undone and lr is halved.")
    start = st.select_slider("Starting learning rate", [0.001, 0.01, 0.1, 0.5, 1.0, 2.0], value=1.0)
    _, _, fixed = gradient_descent(X_train_s, y_train, kind, start, 3000)
    w, b, adapt, lr_hist = gd_adaptive(X_train_s, y_train, kind, start)
    c1, c2 = st.columns(2)
    c1.metric("Fixed lr - converged at", converged_at(fixed))
    c2.metric("Adaptive lr - stopped at", len(adapt) - 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    if converged_at(fixed) != "diverged":
        ax[0].plot(fixed, label="fixed")
    ax[0].plot(adapt, label="adaptive", lw=2)
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[0].set_title("loss")
    ax[1].plot(lr_hist, color="darkorange")
    ax[1].set_yscale("log")
    ax[1].set_title("learning rate picked by the model")
    st.pyplot(fig)
    st.write(f"Adaptive GD test {metric_name}: **{gd_score(X_test_s, y_test, w, b, kind):.4f}**")

    st.subheader("(b) Auto-improver")
    st.caption("Tries ideas one by one and keeps a change only if CV score goes up.")
    with st.spinner("learning..."):
        log, cfg, best, std, test, _ = auto_improve(task, var_th, corr_th, k)
    st.dataframe(log.style.format({"CV": "{:.4f}"}), hide_index=True, use_container_width=True)
    st.success(f"Final config: {cfg} | CV {metric_name} {best:.4f} | Test {metric_name} {test:.4f}")

elif step == "8. Comparison":
    with st.spinner("putting it all together..."):
        res = results_table(task, var_th, corr_th, k, 5).copy()
        test_col = "Test R2" if task == "Regression" else "Test Accuracy"
        sets = feature_sets(task, var_th, corr_th, k)
        res["GD iters (lr=0.1)"] = [str(converged_at(gradient_descent(a, y_train, kind, 0.1, 5000)[2])) for a, _ in sets.values()]
        table = res[["# features", "CV mean", "CV std", test_col, "GD iters (lr=0.1)"]].rename(columns={test_col: "Test score"})
        _, g_mean, g_std, g_test, _, g_n = run_grid(task)
        table.loc["GridSearchCV"] = [g_n, g_mean, g_std, g_test, "-"]
        _, _, s_best, s_std, s_test, s_n = auto_improve(task, var_th, corr_th, k)
        table.loc["Self-learning"] = [s_n, s_best, s_std, s_test, "-"]
    st.dataframe(table.style.format({"CV mean": "{:.4f}", "CV std": "{:.4f}", "Test score": "{:.4f}", "# features": "{:.0f}"}),
                 use_container_width=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["CV mean"].astype(float), 0.4, label="CV mean")
    ax.bar(x + 0.2, table["Test score"].astype(float), 0.4, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, rotation=30, ha="right")
    ax.set_ylim(table["CV mean"].astype(float).min() - 0.08, 1)
    ax.legend()
    st.pyplot(fig)

    st.subheader("Observations")
    st.markdown("""
- **Backward / Forward** gave the best trade-off: about half the features with the same or better CV score.
- **Low Variance** is a rough filter - skewed but useful columns (e.g. `fare`, `age`) get dropped.
- **High Correlation** removes duplicate info but can throw out the strongest predictor (e.g. `weight` for mpg).
- **Factor Analysis** gives the fewest features and fastest GD convergence but loses accuracy and is harder to explain.
- **Learning rate:** too small = slow, too big = diverges. Fewer / uncorrelated features usually converge faster.
- **GridSearchCV + polynomial features** gave the lowest error for regression (the mpg relation is curved).
- **Self-learning:** the adaptive lr fixes a bad learning rate by itself, and the auto-improver only keeps changes that really improve CV.
""")
