"""
Weather Prediction Using Regression Techniques
Predict daily precipitation (RR) from TG, TN, TX, CC, FG, FX, HU, PP, QQ, SS
Models: Linear Regression, Ridge, Lasso

Usage:
    python weather_regression.py path/to/weather.csv
    python weather_regression.py --demo        # synthetic data, to test the pipeline
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FEATURES = ["TG", "TN", "TX", "CC", "FG", "FX", "HU", "PP", "QQ", "SS"]
TARGET = "RR"
RIDGE_ALPHAS = [0.01, 0.1, 1, 10, 100]
LASSO_ALPHAS = [0.001, 0.01, 0.1, 1, 10]


# ----------------------------------------------------------------- 1. LOAD
def demo_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    tg = rng.normal(10, 8, n)
    df = pd.DataFrame({
        "TG": tg,
        "TN": tg - rng.normal(4, 1, n),
        "TX": tg + rng.normal(4, 1, n),
        "CC": rng.uniform(0, 8, n),
        "FG": rng.gamma(4, 1, n),
        "HU": rng.uniform(40, 100, n),
        "PP": rng.normal(10150, 80, n),
        "QQ": rng.uniform(20, 300, n),
    })
    df["FX"] = df["FG"] * 2 + rng.normal(0, 1, n)
    df["SS"] = np.clip(10 - df["CC"] * 1.2 + rng.normal(0, 1, n), 0, None)
    df["RR"] = np.clip(0.05 * df["CC"] + 0.03 * (df["HU"] - 70) - 0.004 * (df["PP"] - 10150)
                       + rng.normal(0, 1.5, n), 0, None)
    df.loc[rng.choice(n, 60, replace=False), "HU"] = -9999   # simulate missing codes
    return df


def load_data(path):
    df = pd.read_csv(path)
    # Kaggle version may prefix columns with a station name (e.g. BASEL_TG).
    # Map any column called CODE or <STATION>_CODE to the plain code, using the first station found.
    upper = {c: c.upper() for c in df.columns}
    wanted = FEATURES + [TARGET]
    mapping, station = {}, None
    for c, u in upper.items():
        for code in wanted:
            if u == code or u.endswith("_" + code):
                st = u[: -len(code) - 1] if u != code else ""
                if station is None:
                    station = st
                if st == station:
                    mapping[c] = code
    df = df[list(mapping)].rename(columns=mapping)
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        sys.exit(f"Columns not found in dataset: {missing}\nAvailable: {list(pd.read_csv(path, nrows=1).columns)}")
    return df[wanted]


# ------------------------------------------------------------ 2. PREPROCESS
def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    df = demo_data() if sys.argv[1] == "--demo" else load_data(sys.argv[1])

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace(-9999, np.nan)              # ECA&D missing-value code
    print("Shape:", df.shape)
    print("\nMissing values per column:\n", df.isna().sum())

    df = df.dropna(subset=[TARGET])             # cannot learn from rows without a target
    X, y = df[FEATURES], df[TARGET]

    # ---- correlation analysis
    corr = df.corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    plt.tight_layout(); plt.savefig("correlation_heatmap.png", dpi=150); plt.close()
    print("\nCorrelation of each feature with RR:\n", corr[TARGET].drop(TARGET).sort_values())
    high = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
            if abs(corr.loc[a, b]) > 0.8]
    print("\nHighly correlated feature pairs (|r|>0.8) -> multicollinearity:")
    for a, b, r in high:
        print(f"  {a} - {b}: {r:.2f}")

    # ---- split, impute (median), scale. Fit on TRAIN only to avoid leakage.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sc = StandardScaler().fit(imp.transform(X_tr))
    X_tr_s = sc.transform(imp.transform(X_tr))
    X_te_s = sc.transform(imp.transform(X_te))

    def evaluate(name, model):
        model.fit(X_tr_s, y_tr)
        p_tr, p_te = model.predict(X_tr_s), model.predict(X_te_s)
        return {
            "Model": name,
            "Train MSE": mean_squared_error(y_tr, p_tr),
            "Test MSE": mean_squared_error(y_te, p_te),
            "Test RMSE": np.sqrt(mean_squared_error(y_te, p_te)),
            "Test MAE": mean_absolute_error(y_te, p_te),
            "Train R2": r2_score(y_tr, p_tr),
            "Test R2": r2_score(y_te, p_te),
            "Non-zero coefs": int(np.sum(np.abs(model.coef_) > 1e-10)),
        }, model.coef_

    results, coefs = [], {}

    # ------------------------------------------------- 3. LINEAR REGRESSION
    r, c = evaluate("Linear", LinearRegression())
    results.append(r); coefs["Linear"] = c
    print("\n=== Linear Regression ===")
    print(pd.Series(c, index=FEATURES).round(4).to_string())
    print(f"Intercept-included metrics: Test MSE={r['Test MSE']:.4f}, Test R2={r['Test R2']:.4f}")

    # ------------------------------------------------------------- 4. RIDGE
    for a in RIDGE_ALPHAS:
        r, c = evaluate(f"Ridge (a={a})", Ridge(alpha=a))
        results.append(r); coefs[f"Ridge a={a}"] = c

    # ------------------------------------------------------------- 5. LASSO
    for a in LASSO_ALPHAS:
        r, c = evaluate(f"Lasso (a={a})", Lasso(alpha=a, max_iter=20000))
        results.append(r); coefs[f"Lasso a={a}"] = c

    res = pd.DataFrame(results).set_index("Model")
    coef_df = pd.DataFrame(coefs, index=FEATURES)
    pd.set_option("display.width", 200)
    print("\n=== Coefficients (standardised features) ===\n", coef_df.round(4))
    print("\n=== Comparative results ===\n", res.round(4))
    res.round(4).to_csv("model_comparison.csv")
    coef_df.round(4).to_csv("coefficients.csv")

    # -------------------------------------- 6. LASSO ZERO COEFFICIENTS
    print("\n=== Features eliminated by Lasso (coef = 0) ===")
    for a in LASSO_ALPHAS:
        z = [f for f, v in zip(FEATURES, coefs[f"Lasso a={a}"]) if abs(v) < 1e-10]
        print(f"alpha={a}: {z if z else 'none'}")

    # ------------------------------------------ 7. ALPHA EFFECT PLOTS
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for j, (fam, alphas) in enumerate([("Ridge", RIDGE_ALPHAS), ("Lasso", LASSO_ALPHAS)]):
        for f in FEATURES:
            ax[0, j].plot(range(len(alphas)), [coefs[f"{fam} a={a}"][FEATURES.index(f)] for a in alphas],
                          marker="o", label=f)
        ax[0, j].set_xticks(range(len(alphas))); ax[0, j].set_xticklabels(alphas)
        ax[0, j].set_title(f"{fam}: coefficient shrinkage"); ax[0, j].set_xlabel("alpha")
        ax[0, j].axhline(0, color="k", lw=.5)
        tr = [res.loc[f"{fam} (a={a})", "Train R2"] for a in alphas]
        te = [res.loc[f"{fam} (a={a})", "Test R2"] for a in alphas]
        ax[1, j].plot(range(len(alphas)), tr, marker="o", label="Train R2")
        ax[1, j].plot(range(len(alphas)), te, marker="s", label="Test R2")
        ax[1, j].set_xticks(range(len(alphas))); ax[1, j].set_xticklabels(alphas)
        ax[1, j].set_title(f"{fam}: R2 vs alpha"); ax[1, j].set_xlabel("alpha"); ax[1, j].legend()
    ax[0, 0].legend(ncol=2, fontsize=7)
    plt.tight_layout(); plt.savefig("alpha_effects.png", dpi=150); plt.close()

    # ------------------------------------------------ 8. CONCLUSION
    best = res["Test R2"].idxmax()
    print(f"\nBest model by Test R2: {best} (R2={res.loc[best, 'Test R2']:.4f}, "
          f"MSE={res.loc[best, 'Test MSE']:.4f})")
    print("""
Interpretation guide:
- Ridge shrinks all coefficients smoothly toward 0 but never exactly to 0; it stabilises
  correlated predictors (e.g. TG/TN/TX). Small alpha ~ Linear Regression; large alpha
  underfits (higher bias, lower variance).
- Lasso's L1 penalty drives weak / redundant coefficients exactly to 0, performing
  automatic feature selection and giving a simpler model. Very large alpha zeroes
  everything and the model predicts the mean of RR (R2 ~ 0).
- Best alpha balances bias and variance: check where Test R2 peaks / Test MSE is minimal.
""")


if __name__ == "__main__":
    main()