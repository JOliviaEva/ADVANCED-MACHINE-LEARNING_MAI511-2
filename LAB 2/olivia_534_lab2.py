#lab 2 - lasso & ridge regression on birth weight data
#run: streamlit run app.py

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
px.defaults.color_discrete_sequence = ["#d63384", "#9b59b6", "#6d1b45", "#f48fb1"]

#settings
DATA_PATH = Path(__file__).parent / "maternal_births.csv"
TARGET = "birth_weight_g"
LOW_BW_G = 2500  #low birth weight cut-off
NUMERIC = ["mage", "fage", "weeks", "visits", "gained"]
CATEGORICAL = ["mature", "premie", "sex", "habit", "marital", "whitemom"]
FEATURES = NUMERIC + CATEGORICAL
MODEL_COLORS = {"Linear": "#6d1b45", "Lasso": "#e83e8c", "Ridge": "#9b59b6"}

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


#load data
def load_raw():
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=[c for c in ["rownames"] if c in df.columns])


def prepare(df):
    #lbs -> grams, drop lowbirthweight (it leaks the target)
    out = df.copy()
    out[TARGET] = (out["weight"] * 453.592).round(0)
    return out.drop(columns=["weight", "lowbirthweight"])


#preprocess
def build_preprocessor(scale=True):
    #impute, one-hot encode, scale
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ], verbose_feature_names_out=False)


#train models
def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def train_all(df, test_size=0.2, seed=42, folds=5, scale=True,
              lasso_alphas=np.logspace(-2, 3, 40), ridge_alphas=np.logspace(-3, 4, 40)):
    #linear baseline + lasso and ridge tuned with gridsearchcv
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET],
                                                        test_size=test_size, random_state=seed)
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)

    def pipe(model):
        return Pipeline([("prep", build_preprocessor(scale)), ("model", model)])

    out = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
           "models": {}, "preds": {}, "metrics": {}, "coefs": {}, "cv_curves": {}, "best_alpha": {}}

    #baseline
    out["models"]["Linear"] = pipe(LinearRegression()).fit(X_train, y_train)

    #lasso and ridge
    for name, est, grid in [("Lasso", Lasso(max_iter=50_000), lasso_alphas),
                            ("Ridge", Ridge(), ridge_alphas)]:
        gs = GridSearchCV(pipe(est), {"model__alpha": grid}, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=-1, return_train_score=True)
        gs.fit(X_train, y_train)
        out["models"][name] = gs.best_estimator_  #refit with best alpha
        out["best_alpha"][name] = gs.best_params_["model__alpha"]
        r = gs.cv_results_
        out["cv_curves"][name] = pd.DataFrame({"alpha": grid, "cv_rmse": -r["mean_test_score"],
                                               "train_rmse": -r["mean_train_score"]})

    #test set results
    for name, m in out["models"].items():
        p = m.predict(X_test)
        out["preds"][name] = p
        out["metrics"][name] = metrics(y_test, p)
        names = m.named_steps["prep"].get_feature_names_out()
        out["coefs"][name] = pd.Series(m.named_steps["model"].coef_, index=names)

    out["metrics_df"] = pd.DataFrame(out["metrics"]).T
    out["coef_df"] = pd.DataFrame(out["coefs"])
    out["zeroed"] = out["coef_df"].index[np.isclose(out["coef_df"]["Lasso"], 0)].tolist()
    return out


def unscaled_comparison(df, seed=42, test_size=0.2, folds=5):
    #same models with and without scaling
    rows = []
    for scale in (True, False):
        r = train_all(df, test_size, seed, folds, scale=scale)
        for m in ("Lasso", "Ridge"):
            rows.append({"Scaling": "StandardScaler" if scale else "None", "Model": m,
                         "Best alpha": r["best_alpha"][m], **r["metrics"][m],
                         "Zero coefs": int(np.isclose(r["coefs"][m], 0).sum())})
    return pd.DataFrame(rows)


st.set_page_config(page_title="Birth Weight Prediction", layout="wide")

#styles
st.markdown("""
<style>
.simple {border-left: 4px solid #d63384; background: #fce4ef; color: #3d1028;
         padding: .7rem 1rem; border-radius: 6px; margin: .5rem 0 1rem 0;}
.card {border:1px solid #f3a6c8; background:#fff; color:#3d1028; border-radius:8px; padding:.8rem 1rem; height:100%;}
.card h4 {margin:0 0 .3rem 0; font-size:1.05rem; color:#a61e61;}
.simple b, .card b, .simple i, .card i {color:#3d1028;}
.simple code, .card code {color:#a61e61; background:#fff0f6;}
h1, h2, h3 {color:#a61e61 !important;}
</style>
""", unsafe_allow_html=True)


def simple(text):
    st.markdown(f'<div class="simple">{text}</div>', unsafe_allow_html=True)


def card(col, title, text):
    col.markdown(f'<div class="card"><h4>{title}</h4>{text}</div>', unsafe_allow_html=True)


def style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10),
                      legend=dict(orientation="h", y=-0.22))
    return fig


st.title("Predicting a Baby's Birth Weight")
st.write("Can we estimate how much a baby will weigh at birth from the mother's pregnancy details? "
         "We compare three models (Linear, Lasso and Ridge regression) and find the best one.")

#sidebar
with st.sidebar:
    st.header("Settings")
    test_size = st.slider("Share of data kept for testing", 0.1, 0.4, 0.2, 0.05,
                          help="The model never sees this part while learning. We use it at the end, like a final exam.")
    folds = st.select_slider("Cross-validation folds", [3, 5, 10], value=5,
                             help="How many mini-exams to use when choosing α.")
    with st.expander("Advanced"):
        seed = st.number_input("Random seed", 0, 9999, 42)
        lasso_rng = st.slider("Lasso α range (log10)", -4.0, 4.0, (-2.0, 3.0), 0.5)
        ridge_rng = st.slider("Ridge α range (log10)", -4.0, 6.0, (-3.0, 4.0), 0.5)
        n_alpha = st.slider("How many α values to try", 10, 80, 40, 5)
    st.divider()
    st.markdown("**We predict:** baby's birth weight (grams)\n\n"
                f"**Below {LOW_BW_G:,} g** = *low birth weight* (WHO)")


@st.cache_data
def get_data():
    raw = load_raw()
    return raw, prepare(raw)


@st.cache_resource(show_spinner="Training the models... (takes a few seconds)")
def get_results(test_size, seed, folds, lasso_rng, ridge_rng, n_alpha):
    _, df = get_data()
    return train_all(df, test_size, seed, folds,
                          lasso_alphas=np.logspace(*lasso_rng, n_alpha),
                          ridge_alphas=np.logspace(*ridge_rng, n_alpha))


raw, df = get_data()
seed = int(seed)
res = get_results(test_size, seed, folds, lasso_rng, ridge_rng, n_alpha)
M = res["metrics_df"]
best_a = res["best_alpha"]
winner = M.loc[["Lasso", "Ridge"], "RMSE"].idxmin()

FRIENDLY = {"mage": "Mother's age", "fage": "Father's age", "weeks": "Weeks of pregnancy",
            "visits": "Doctor visits", "gained": "Weight gained (lb)", "mature_younger mom": "Mother under 35",
            "premie_premie": "Born early (<37 wks)", "sex_male": "Baby is a boy", "habit_smoker": "Mother smokes",
            "marital_not married": "Not married", "whitemom_white": "Mother is white"}


def friendly(idx):
    return [FRIENDLY.get(i, i) for i in idx]


tabs = st.tabs(["1. The Data", "2. Prepare", "3. The Models", "4. Compare", "5. Try It"])

#data
with tabs[0]:
    st.subheader("Our dataset: 1,000 real births")
    simple("Every row is one baby born in the USA in 2014. For each one we know details about the "
           "<b>mother's pregnancy</b> (age, weeks pregnant, weight gained, smoking...) and the <b>baby's weight "
           "at birth</b>. We want the computer to learn the link between the two.")

    c = st.columns(4)
    c[0].metric("Rows (babies)", f"{df.shape[0]:,}")
    c[1].metric("Columns", df.shape[1])
    c[2].metric("Missing values", int(df.isna().sum().sum()))
    c[3].metric("Duplicate rows", int(df.duplicated().sum()))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**What each column means**")
        var_df = pd.DataFrame({"Column": list(FEATURE_INFO), "Meaning": list(FEATURE_INFO.values()),
                               "Type": ["Number" if f in NUMERIC else "Category" for f in FEATURE_INFO]})
        var_df.loc[len(var_df)] = ["birth_weight_g", "Baby's birth weight in grams (what we predict)", "Target"]
        st.dataframe(var_df, hide_index=True, use_container_width=True, height=460)
    with right:
        st.markdown("**Which columns have gaps?**")
        miss = df.isna().sum()
        miss = miss[miss > 0].rename("missing rows").to_frame()
        miss["% of data"] = (miss["missing rows"] / len(df) * 100).round(1)
        miss.index = [FEATURE_INFO.get(i, i) for i in miss.index]
        st.dataframe(miss, use_container_width=True)
        st.caption("We fill these gaps in step 2.")
        st.info("We removed the column `lowbirthweight` because it is calculated **from the answer itself**. "
                "Keeping it would be like giving the model the answer sheet.")

    with st.expander("Summary statistics (mean, min, max...)"):
        st.dataframe(df.describe().T.round(1), use_container_width=True)
        st.dataframe(df.describe(include="object").T, use_container_width=True)
    with st.expander("See the raw data"):
        st.dataframe(raw.head(30), use_container_width=True)

    st.subheader("What affects birth weight? Let's look")
    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.histogram(df, x=TARGET, nbins=40, color_discrete_sequence=["#d63384"],
                           labels={TARGET: "Birth weight (g)"}, title="How heavy are babies?")
        fig.add_vline(LOW_BW_G, line_dash="dash", annotation_text="low weight line")
        st.plotly_chart(style(fig), use_container_width=True)
        st.caption("Most babies weigh 3,000–3,800 g. A few are very small, and those are the ones doctors worry about.")
    with c2:
        wk = df.groupby("weeks")[TARGET].mean().reset_index()
        fig = px.scatter(df, x="weeks", y=TARGET, opacity=.35, color_discrete_sequence=["#d63384"],
                         labels={TARGET: "Birth weight (g)", "weeks": "Weeks of pregnancy"},
                         title="Longer pregnancy → heavier baby")
        fig.add_trace(go.Scatter(x=wk.weeks, y=wk[TARGET], mode="lines", name="average",
                                 line=dict(color="#6d1b45", width=3)))
        st.plotly_chart(style(fig), use_container_width=True)
        st.caption("The strongest pattern: babies born early weigh much less. Note the curve flattens after ~39 weeks.")
    with c3:
        fig = px.box(df.dropna(subset=["habit"]), x="habit", y=TARGET, color="habit",
                     color_discrete_map={"nonsmoker": "#9b59b6", "smoker": "#e83e8c"},
                     labels={TARGET: "Birth weight (g)", "habit": ""}, title="Smoking → lighter baby")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), use_container_width=True)
        diff = df.groupby("habit")[TARGET].median()
        st.caption(f"Babies of smoking mothers are about {diff['nonsmoker'] - diff['smoker']:.0f} g lighter (median).")

    with st.expander("Explore any column yourself"):
        feat = st.selectbox("Pick a column", FEATURES, format_func=lambda f: FEATURE_INFO[f])
        if feat in NUMERIC:
            fig = px.scatter(df, x=feat, y=TARGET, opacity=.5, color_discrete_sequence=["#d63384"],
                             labels={TARGET: "Birth weight (g)", feat: FEATURE_INFO[feat]})
        else:
            fig = px.box(df, x=feat, y=TARGET, color_discrete_sequence=["#d63384"],
                         labels={TARGET: "Birth weight (g)", feat: FEATURE_INFO[feat]})
        st.plotly_chart(style(fig), use_container_width=True)

#prepare
with tabs[1]:
    st.subheader("Getting the data ready: 5 simple steps")
    simple("Computers only understand <b>complete numbers on a similar scale</b>. So we separate the question "
           "from the answer, fill the gaps, turn words into numbers, split off a test set, and put every column on the same scale.")
    c = st.columns(5)
    card(c[0], "Step 1: Separate X and y", f"<b>X</b> = {len(FEATURES)} features ({len(NUMERIC)} numeric, "
                                     f"{len(CATEGORICAL)} categorical).<br><b>y</b> = <code>birth_weight_g</code> (target).")
    card(c[1], "Step 2: Fill the gaps", "Missing numbers → replaced by the <b>median</b> (middle value).<br>"
                                   "Missing categories → the <b>most common</b> answer.")
    card(c[2], "Step 3: Words to numbers", "<i>smoker / nonsmoker</i> becomes <b>1 / 0</b>.<br>(called <b>one-hot encoding</b>)")
    card(c[3], "Step 4: Split", f"<b>{1 - test_size:.0%}</b> of babies to <b>learn</b> from ({len(res['X_train'])}).<br>"
                          f"<b>{test_size:.0%}</b> kept hidden to <b>test</b> ({len(res['X_test'])}).")
    card(c[4], "Step 5: Scale", "Every number column gets mean = 0 and spread = 1.<br>(called <b>standard scaling</b>)")

    st.markdown("#### Why is scaling so important for Lasso & Ridge?")
    simple("Lasso and Ridge put a <b>penalty on big coefficients</b>. But how big a coefficient is depends on "
           "its units. <i>Weight gained</i> goes from 0 to 98, a <i>smoker</i> flag only goes from 0 to 1. Without "
           "scaling, the penalty would treat them unfairly. After scaling, the penalty is fair to every feature.")
    prep = res["models"]["Ridge"].named_steps["prep"]
    Xt = pd.DataFrame(prep.transform(res["X_train"]), columns=prep.get_feature_names_out())
    before = res["X_train"][NUMERIC].agg(["mean", "std"]).T
    after = Xt[NUMERIC].agg(["mean", "std"]).T
    cmp_df = pd.DataFrame({"Mean before": before["mean"], "Spread before": before["std"],
                           "Mean after": after["mean"].round(2), "Spread after": after["std"].round(2)},
                          index=NUMERIC).rename(index=FEATURE_INFO)
    st.dataframe(cmp_df.round(2), use_container_width=True)
    with st.expander("See the final table the model learns from"):
        st.dataframe(Xt.head(10).round(2), use_container_width=True)
    with st.expander("See the Python code for loading and separating X / y"):
        st.code('''df = pd.read_csv("maternal_births.csv")
df["birth_weight_g"] = df["weight"] * 453.592        #lbs -> grams
df = df.drop(columns=["weight", "lowbirthweight"])   #lowbirthweight leaks the answer

X = df[["mage", "fage", "weeks", "visits", "gained",                 #numeric
        "mature", "premie", "sex", "habit", "marital", "whitemom"]]  #categorical
y = df["birth_weight_g"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)''', language="python")
    st.caption("All these steps are wrapped in one scikit-learn Pipeline, so the test data never "
               "'leaks' into training.")

#models
with tabs[2]:
    st.subheader("Three models, one idea: draw the best straight-line rule")
    simple("All three models learn a rule like: <b>weight = base + a×(weeks) + b×(smoking) + c×(age) + …</b>. "
           "The numbers a, b, c are called <b>coefficients</b>. They show how much each feature matters. "
           "The difference is how <b>strict</b> each model is about those numbers.")
    c = st.columns(3)
    card(c[0], "Linear Regression (baseline)",
         "No rules. Uses every feature as much as it likes.<br><br>"
         "<i>Risk:</i> can learn random noise (<b>over-fitting</b>).")
    card(c[1], "Ridge (L2 penalty)",
         "Turns the <b>volume down</b> on every feature a little.<br><br>"
         "Coefficients get <b>smaller</b> but never exactly zero.")
    card(c[2], "Lasso (L1 penalty)",
         "<b>Mutes</b> the least useful features completely.<br><br>"
         "Some coefficients become <b>exactly 0</b>, so it picks features for you.")

    st.markdown("#### α (alpha) = how strict the penalty is. Try it!")
    simple("α = 0 → no penalty (same as Linear). Small α → gentle. Big α → very strict, and the model "
           "becomes too simple (<b>under-fitting</b>). Move the slider and watch the bars shrink.")
    demo_a = st.select_slider("α", options=[0.01, 0.1, 1.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 5000.0],
                            value=10.0, format_func=lambda a: f"{a:g}", key="demo_alpha")
    Xtr, Xte = prep.transform(res["X_train"]), prep.transform(res["X_test"])
    names = friendly(prep.get_feature_names_out())
    demo = {}
    for name, est in [("Ridge", Ridge(alpha=demo_a)), ("Lasso", Lasso(alpha=demo_a, max_iter=50_000))]:
        est.fit(Xtr, res["y_train"])
        demo[name] = (est.coef_, metrics(res["y_test"], est.predict(Xte)))
    c1, c2 = st.columns(2)
    for col, name in [(c1, "Ridge"), (c2, "Lasso")]:
        coefs, m = demo[name]
        fig = px.bar(x=coefs, y=names, orientation="h", color_discrete_sequence=[MODEL_COLORS[name]],
                     labels={"x": "Coefficient (grams)", "y": ""},
                     title=f"{name} at α = {demo_a:g}  ·  error ≈ {m['RMSE']:.0f} g  ·  zeros: {int(np.isclose(coefs, 0).sum())}")
        lin = res["coefs"]["Linear"].abs().max()
        fig.update_xaxes(range=[-lin * 1.1, lin * 1.1])
        col.plotly_chart(style(fig, 400), use_container_width=True)

    st.markdown("#### How do we find the best α? GridSearchCV + cross-validation")
    simple(f"Instead of guessing, the computer <b>tries {n_alpha} different α values</b> (the “grid”). For each one "
           f"it runs <b>{folds} mini-exams</b>: split the training data into {folds} parts, learn on {folds - 1}, "
           f"test on the 1 left over, repeat. The α with the <b>lowest average error</b> wins.")

    def cv_fig(name):
        cvd = res["cv_curves"][name]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cvd.alpha, y=cvd.cv_rmse, mode="lines+markers", name="Error on mini-exams",
                                 line=dict(color=MODEL_COLORS[name], width=2)))
        fig.add_trace(go.Scatter(x=cvd.alpha, y=cvd.train_rmse, mode="lines", name="Error on training data",
                                 line=dict(color="gray", dash="dot", width=2)))
        fig.add_vline(best_a[name], line_dash="dash", annotation_text=f"best α = {best_a[name]:.3g}")
        fig.update_xaxes(type="log", title="α (log scale) → stricter")
        fig.update_yaxes(title="Error, RMSE (g)")
        fig.update_layout(title=f"{name}: error for every α tried")
        return style(fig, 380)

    c1, c2 = st.columns(2)
    c1.plotly_chart(cv_fig("Lasso"), use_container_width=True)
    c2.plotly_chart(cv_fig("Ridge"), use_container_width=True)
    st.caption("Reading the curve: on the right, α is too strict and the error shoots up (under-fitting). "
               "The best α sits where the curve is lowest.")

    c = st.columns(3)
    c[0].metric("Linear", "no α needed")
    c[1].metric("Lasso best α", f"{best_a['Lasso']:.3g}")
    c[2].metric("Ridge best α", f"{best_a['Ridge']:.3g}")
    rng = {"Lasso": lasso_rng, "Ridge": ridge_rng}
    st.caption(" · ".join(f"{m} α grid: {n_alpha} values from 10^{rng[m][0]:g} to 10^{rng[m][1]:g} (log-spaced)"
                          for m in ["Lasso", "Ridge"]))

    st.markdown("#### Final models on the hidden test set")
    simple("After the search, each model is <b>trained again on all the training data using its best α</b> "
           "(GridSearchCV does this automatically with <code>refit=True</code>). Then we test it on the babies it has never seen.")
    for col, name in zip(st.columns(3), ["Linear", "Lasso", "Ridge"]):
        m = M.loc[name]
        title = {"Linear": "Linear (baseline)", "Lasso": f"Lasso (α = {best_a['Lasso']:.3g})",
                 "Ridge": f"Ridge (α = {best_a['Ridge']:.3g})"}[name]
        card(col, title, f"MAE = <b>{m.MAE:.1f} g</b><br>MSE = <b>{m.MSE:,.0f} g²</b><br>"
                         f"RMSE = <b>{m.RMSE:.1f} g</b><br>R² = <b>{m.R2:.3f}</b>")

#compare
with tabs[3]:
    st.subheader("Which model predicts best on the hidden test babies?")
    simple("We judge each model by how far its guesses are from the real weights. "
           "<b>MAE</b> = average miss in grams. <b>MSE</b> = average of squared misses (punishes big "
           "mistakes). <b>RMSE</b> = square root of MSE, back in grams. <b>R²</b> = share of the "
           "variation explained (1 = perfect, 0 = no better than guessing the average). Lower error and higher R² are better.")
    show = M.copy()
    show.insert(0, "Best α", ["–", f"{best_a['Lasso']:.3g}", f"{best_a['Ridge']:.3g}"])
    st.dataframe(show.style.format({"MAE": "{:.1f}", "MSE": "{:,.0f}", "RMSE": "{:.1f}", "R2": "{:.3f}"})
                 .highlight_min(subset=["MAE", "MSE", "RMSE"], color="#f8c8dc")
                 .highlight_max(subset=["R2"], color="#f8c8dc"), use_container_width=True)
    st.success(f"On average every model misses by about **{M['MAE'].mean():.0f} g** (MAE) and explains about "
               f"**{M['R2'].mean():.0%}** of the variation in birth weight. The three are almost tied, and "
               f"**{winner}** is ahead by a tiny margin.")

    mlong = M.reset_index(names="Model").melt("Model", var_name="Metric")
    cols = st.columns(4)
    for col, metric in zip(cols, ["MAE", "MSE", "RMSE", "R2"]):
        fig = px.bar(mlong[mlong.Metric == metric], x="Model", y="value", color="Model", text_auto=".3g",
                     color_discrete_map=MODEL_COLORS, title=metric)
        fig.update_layout(showlegend=False)
        col.plotly_chart(style(fig, 280), use_container_width=True)

    st.markdown("#### Coefficients: what each model learned")
    coef = res["coef_df"].copy()
    coef.index = friendly(coef.index)
    clong = coef.reset_index(names="feature").melt("feature", var_name="Model", value_name="coef")
    fig = px.bar(clong, y="feature", x="coef", color="Model", barmode="group", orientation="h",
                 color_discrete_map=MODEL_COLORS, labels={"coef": "Effect on birth weight (grams)", "feature": ""})
    st.plotly_chart(style(fig, 460), use_container_width=True)
    zeroed = friendly(res["zeroed"])
    if zeroed:
        st.success(f"**Lasso switched off:** {', '.join(zeroed)} (coefficient = 0). "
                   "It decided these features don't really help predict birth weight.")
    with st.expander("See the coefficient numbers"):
        st.dataframe(coef.round(1), use_container_width=True)

    st.markdown("#### Actual vs predicted")
    st.caption("Each dot is one test baby. Dots on the dashed line = perfect guess.")

    def avp(name):
        y, p = res["y_test"], res["preds"][name]
        fig = px.scatter(x=y, y=p, opacity=.65, color_discrete_sequence=[MODEL_COLORS[name]],
                         labels={"x": "Real weight (g)", "y": "Predicted weight (g)"}, title=name)
        lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect",
                                 line=dict(color="gray", dash="dash")))
        fig.update_layout(showlegend=False)
        return style(fig, 360)

    c = st.columns(3)
    for col, name in zip(c, ["Linear", "Lasso", "Ridge"]):
        col.plotly_chart(avp(name), use_container_width=True)
    st.caption("Notice: the models do well for normal-weight babies but **over-predict very small babies**.")

    with st.expander("Experiment: what if we DON'T scale the features?"):
        if st.button("Run the experiment"):
            with st.spinner("Training again without scaling..."):
                st.dataframe(unscaled_comparison(df, seed, test_size, folds).round(3),
                             hide_index=True, use_container_width=True)
            st.caption("Without scaling, the best α and the features Lasso switches off both change, because the penalty "
                       "now depends on units instead of real importance.")

#try it
with tabs[4]:
    st.subheader("Enter a mother's details, get a predicted birth weight")
    c1, c2, c3 = st.columns(3)
    with c1:
        weeks = st.slider("Weeks of pregnancy", 22, 45, 39)
        gained = st.slider("Weight gained (lb)", 0, 90, 30)
        habit = st.radio("Does the mother smoke?", ["nonsmoker", "smoker"], horizontal=True)
    with c2:
        mage = st.slider("Mother's age", 14, 50, 28)
        fage = st.slider("Father's age", 15, 70, 31)
        visits = st.slider("Doctor visits", 0, 40, 12)
    with c3:
        sex = st.radio("Baby's sex", ["female", "male"], horizontal=True)
        marital = st.radio("Marital status", ["married", "not married"], horizontal=True)
        whitemom = st.radio("Mother's race", ["white", "not white"], horizontal=True)

    def profile(**over):
        row = dict(mage=mage, fage=fage, weeks=weeks, visits=visits, gained=gained, sex=sex,
                   habit=habit, marital=marital, whitemom=whitemom)
        row.update(over)
        row["mature"] = "mature mom" if row["mage"] >= 35 else "younger mom"
        row["premie"] = "premie" if row["weeks"] < 37 else "full term"
        return pd.DataFrame([row])[FEATURES]

    x = profile()
    preds = {n: float(res["models"][n].predict(x)[0]) for n in ["Linear", "Lasso", "Ridge"]}
    cols = st.columns(len(preds))
    for col, (n, v) in zip(cols, preds.items()):
        col.metric(n, f"{v:,.0f} g", f"≈ {v / 1000:.2f} kg", delta_color="off")

    main = list(preds.values())[-1]
    if main < LOW_BW_G:
        st.error(f"**Low birth weight risk:** {main:,.0f} g is below {LOW_BW_G:,} g.")
    elif main > 4000:
        st.warning(f"**Large baby:** {main:,.0f} g is above 4,000 g.")
    else:
        st.success(f"**Healthy range:** {main:,.0f} g (2,500–4,000 g).")

    st.markdown("**What if the pregnancy were shorter or longer, and what if the mother smoked?**")
    curve_model = res["models"][winner]
    wf = pd.concat([profile(weeks=int(w), habit=h).assign(Mother=h) for h in ["nonsmoker", "smoker"]
                    for w in range(26, 44)])
    wf["pred"] = curve_model.predict(wf[FEATURES])
    fig = px.line(wf, x="weeks", y="pred", color="Mother", markers=True,
                  color_discrete_map={"nonsmoker": "#9b59b6", "smoker": "#e83e8c"},
                  labels={"pred": "Predicted birth weight (g)", "weeks": "Weeks of pregnancy"})
    fig.add_hrect(0, LOW_BW_G, fillcolor="rgba(214,51,132,.10)", line_width=0,
                  annotation_text="low birth weight zone", annotation_position="bottom left")
    fig.update_yaxes(range=[max(0, wf.pred.min() - 300), wf.pred.max() + 300])
    st.plotly_chart(style(fig), use_container_width=True)

