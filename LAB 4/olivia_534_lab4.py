# lab 4 - comparative analysis of PCA, LDA and ICA (breast cancer wisconsin)

# run: python olivia_534_lab4.py   (each figure opens in a window; close it to continue)



# %% [markdown]
# # Lab Exercise 4 – Comparative Analysis of PCA, LDA and ICA
#
# **Scenario:** a healthcare research organisation has patient data with many correlated numerical attributes.
# We want to simplify it while keeping the useful information, and compare three techniques:
#
# | Technique | Full name | Type |
# |---|---|---|
# | **PCA** | Principal Component Analysis | Unsupervised – keeps maximum variance |
# | **LDA** | Linear Discriminant Analysis | Supervised – maximises class separation |
# | **ICA** | Independent Component Analysis | Unsupervised – finds statistically independent sources |
#
# **Dataset:** Breast Cancer Wisconsin (scikit-learn) – 569 patients, 30 numerical features of cell nuclei, 2 classes (Malignant / Benign).
#
# **Contents**
# 1. Setup & data loading
# 2. Exploration & preprocessing (standardisation)
# 3. PCA – variance retained
# 4. LDA – class separation
# 5. ICA – independent components
# 6. Comparison of all three techniques
# 7. Analysis & discussion

# %% [markdown]
# ## 1. Setup

# %%
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import kurtosis

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import silhouette_score

try:
    from IPython.display import display
except ImportError:  # plain python without IPython
    display = print

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---- plot style: one consistent look for every figure ----
BLUE, ORANGE = "#2a78d6", "#eb6834"          # Benign, Malignant
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
CLASS_COLORS = {"Malignant": ORANGE, "Benign": BLUE}
CLASS_ORDER = ["Malignant", "Benign"]
DIVERGING = LinearSegmentedColormap.from_list("div", [ORANGE, "#f1f0ed", BLUE])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f4f3f0", "#8db8ec", BLUE, "#0d3b73"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 110, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})


def class_scatter(ax, x, y_vals, labels, title, xlabel, ylabel):
    """Scatter coloured by class with a thin surface ring so overlapping points stay visible."""
    for name in CLASS_ORDER:
        m = labels == name
        ax.scatter(x[m], y_vals[m], s=28, color=CLASS_COLORS[name], alpha=0.75,
                   edgecolor=SURFACE, linewidth=0.6, label=f"{name} (n={m.sum()})")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(loc="best")


def fisher_ratio(z, y):
    """Class separation of a 1-D projection: (mean difference)^2 / (sum of class variances)."""
    a, b = z[y == 0], z[y == 1]
    return (a.mean() - b.mean()) ** 2 / (a.var() + b.var())

# %% [markdown]
# ## 2. Load the dataset and inspect it

# %%
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target                                   # 0 = malignant, 1 = benign
labels = np.where(y == 0, "Malignant", "Benign")

print("Original dataset dimensions:", X.shape)
print(f"  samples  : {X.shape[0]}")
print(f"  features : {X.shape[1]}")
print("Missing values:", int(X.isna().sum().sum()))
print("\nClass distribution:")
print(pd.Series(labels).value_counts().to_string())
display(X.describe().T.head(10).round(2))

# %% [markdown]
# ### Why preprocessing is needed
# The features live on very different scales (e.g. `area` is in the hundreds/thousands, `smoothness` is ~0.1)
# and many of them are strongly correlated (radius, perimeter and area all describe size).
# PCA and ICA are driven by variance, so without standardisation the large-scale features would dominate.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [0.7, 1.4, 1.4]})

# class balance
counts = pd.Series(labels).value_counts().reindex(CLASS_ORDER)
axes[0].bar(counts.index, counts.values, color=[CLASS_COLORS[c] for c in counts.index], width=0.6)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 6, f"{v} ({v / len(y):.0%})", ha="center", color=INK)
axes[0].set(title="Class balance", ylabel="Patients")
axes[0].grid(axis="x", visible=False)

# raw vs standardised scale of the 10 "mean" features
mean_cols = [c for c in X.columns if c.startswith("mean")]
short = [c.replace("mean ", "") for c in mean_cols]
scaler = StandardScaler()
X_std = scaler.fit_transform(X)
X_std_df = pd.DataFrame(X_std, columns=X.columns)

box_kw = dict(patch_artist=True, orientation="horizontal", widths=0.6, showfliers=False,
              medianprops=dict(color=INK), boxprops=dict(facecolor="#cfe0f6", edgecolor=MUTED),
              whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
axes[1].boxplot([X[c] for c in mean_cols], tick_labels=short, **box_kw)
axes[1].set_xscale("log")
axes[1].set(title="Before: raw feature scales (log axis)", xlabel="Value")
axes[2].boxplot([X_std_df[c] for c in mean_cols], tick_labels=short, **box_kw)
axes[2].set(title="After: standardised (mean 0, std 1)", xlabel="z-score")
plt.tight_layout()
plt.show()

print("After standardisation -> mean range: [%.2e, %.2e], std range: [%.3f, %.3f]"
      % (X_std.mean(0).min(), X_std.mean(0).max(), X_std.std(0).min(), X_std.std(0).max()))

# %% [markdown]
# ### Feature correlation – evidence of redundancy

# %%
corr = X.corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, cmap=DIVERGING.reversed(), vmin=-1, vmax=1, center=0, square=True,
            cbar_kws={"label": "Pearson r", "shrink": 0.7}, linewidths=0.3, linecolor=SURFACE, ax=ax)
ax.set_title("Correlation between the 30 original features")
plt.tight_layout()
plt.show()

upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
high = upper.stack()
print(f"Feature pairs with |r| > 0.9: {(high.abs() > 0.9).sum()} of {len(high)}")
print("Top 5 most correlated pairs:")
print(high.abs().sort_values(ascending=False).head(5).round(3).to_string())

# %% [markdown]
# ## 3. Principal Component Analysis (PCA)
#
# PCA finds orthogonal directions (principal components) along which the data varies the most.
# It is the eigen-decomposition of the covariance matrix: each eigenvector is a component, its eigenvalue is the variance it explains.
# Class labels are **not** used.
#
# We first fit PCA with all 30 components to study the variance, then keep the smallest number of components that retains **95 %** of the variance.

# %%
t0 = time.perf_counter()
pca_full = PCA(random_state=RANDOM_STATE).fit(X_std)
pca_full_time = time.perf_counter() - t0

evr = pca_full.explained_variance_ratio_
cum = np.cumsum(evr)
n90 = int(np.argmax(cum >= 0.90) + 1)
n95 = int(np.argmax(cum >= 0.95) + 1)
n99 = int(np.argmax(cum >= 0.99) + 1)

pca_table = pd.DataFrame({
    "Component": [f"PC{i+1}" for i in range(len(evr))],
    "Eigenvalue": pca_full.explained_variance_,
    "Explained variance ratio": evr,
    "Cumulative variance": cum,
})
display(pca_table.head(12).style.format({"Eigenvalue": "{:.3f}",
                                         "Explained variance ratio": "{:.2%}",
                                         "Cumulative variance": "{:.2%}"}).hide(axis="index"))
print(f"Components needed for 90% variance: {n90}")
print(f"Components needed for 95% variance: {n95}")
print(f"Components needed for 99% variance: {n99}")

# %%
k = 15
fig, ax = plt.subplots(figsize=(12, 5))
xs = np.arange(1, k + 1)
ax.bar(xs, evr[:k], color=BLUE, width=0.7, label="Explained variance ratio (per component)")
ax.step(xs, cum[:k], where="mid", color=ORANGE, label="Cumulative explained variance")
ax.plot(xs, cum[:k], "o", color=ORANGE, markersize=6, markeredgecolor=SURFACE)
for thr, lbl in [(0.90, "90%"), (0.95, "95%")]:
    ax.axhline(thr, color=MUTED, linestyle="--", linewidth=1)
    ax.text(k + 0.4, thr, lbl, va="center", color=MUTED)
ax.annotate(f"{n95} components keep\n{cum[n95-1]:.1%} of the variance",
            xy=(n95, cum[n95 - 1]), xytext=(n95 + 1.5, 0.62),
            arrowprops=dict(arrowstyle="->", color=MUTED), color=INK)
for i in range(3):
    ax.text(xs[i], evr[i] + 0.012, f"{evr[i]:.1%}", ha="center", color=INK, fontsize=9)
ax.set(title="PCA – explained variance ratio and cumulative variance",
       xlabel="Principal component", ylabel="Proportion of variance", xticks=xs, ylim=(0, 1.05))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="x", visible=False)
ax.legend(loc="center right")
plt.tight_layout()
plt.show()

# %% [markdown]
# Now reduce the data to the number of components that keep 95 % of the variance, and look at the first two components.

# %%
t0 = time.perf_counter()
pca = PCA(n_components=n95, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_std)
pca_time = time.perf_counter() - t0
print("Dimensions after PCA:", X_pca.shape, f"(30 -> {n95} features, {pca.explained_variance_ratio_.sum():.2%} variance kept)")

# reconstruction error tells how much information is lost
X_rec = pca.inverse_transform(X_pca)
print(f"Mean squared reconstruction error: {np.mean((X_std - X_rec) ** 2):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
class_scatter(axes[0], X_pca[:, 0], X_pca[:, 1], labels, "PCA – first two principal components",
              f"PC1 ({evr[0]:.1%} variance)", f"PC2 ({evr[1]:.1%} variance)")

# biplot arrows: features that pull hardest along PC1, +PC2 and -PC2
load2 = pca.components_[:2].T
picks = [int(np.argmax(load2[:, 0])), int(np.argmax(load2[:, 1])), int(np.argmin(load2[:, 1])),
         int(np.argsort(load2[:, 1])[-2])]
top = list(dict.fromkeys(picks))
scale = 0.75 * np.percentile(np.abs(X_pca[:, :2]), 98) / np.abs(load2[top]).max()
for j in top:
    ex, ey = load2[j, 0] * scale, load2[j, 1] * scale
    axes[0].annotate("", xy=(ex, ey), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    axes[0].text(ex, ey + (0.5 if ey >= 0 else -0.5), X.columns[j], fontsize=8.5, color=INK,
                 ha="center", va="bottom" if ey >= 0 else "top",
                 bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))

# loadings heatmap of the first 5 components
loadings = pd.DataFrame(pca.components_[:5].T, index=X.columns, columns=[f"PC{i+1}" for i in range(5)])
sns.heatmap(loadings, cmap=DIVERGING.reversed(), center=0, ax=axes[1], linewidths=0.3, linecolor=SURFACE,
            cbar_kws={"label": "Loading (weight of feature)"})
axes[1].set_title("PCA loadings – how each feature builds PC1..PC5")
axes[1].tick_params(axis="y", labelsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Observation:** PC1 alone explains ~44 % of the variance. Almost every feature loads positively on it, so PC1 is
# essentially a "tumour size / irregularity" axis – and because malignant tumours are larger and more irregular,
# the two classes separate along PC1 *even though PCA never saw the labels*. PC2 mainly captures
# fractal dimension / smoothness (texture-shape), which helps little with diagnosis.

# %% [markdown]
# ## 4. Linear Discriminant Analysis (LDA)
#
# LDA is **supervised**: it finds the projection that maximises the ratio of *between-class* scatter to *within-class* scatter
# (Fisher's criterion). It can produce at most **(number of classes − 1)** components, so for two classes (Malignant / Benign)
# LDA gives exactly **one** discriminant component (LD1).

# %%
n_classes = len(np.unique(y))
max_lda = min(n_classes - 1, X.shape[1])
print(f"Max LDA components = min(classes - 1, features) = min({n_classes - 1}, {X.shape[1]}) = {max_lda}")

t0 = time.perf_counter()
lda = LinearDiscriminantAnalysis(n_components=max_lda)
X_lda = lda.fit_transform(X_std, y)
lda_time = time.perf_counter() - t0
print("Dimensions after LDA:", X_lda.shape)
print(f"Explained between-class variance ratio: {lda.explained_variance_ratio_}")

ld1 = X_lda[:, 0]
# position on LD1 where the LDA classifier switches class (decision_function = 0)
slope, intercept = np.polyfit(lda.decision_function(X_std), ld1, 1)
threshold = intercept
print(f"Decision threshold on LD1: {threshold:.3f}")
print(f"LDA training accuracy: {lda.score(X_std, y):.2%}")
print(f"Fisher ratio on LD1: {fisher_ratio(ld1, y):.2f}  (vs PC1: {fisher_ratio(X_pca[:, 0], y):.2f})")
for name in CLASS_ORDER:
    v = ld1[labels == name]
    print(f"  {name:9s}: mean LD1 = {v.mean():+.2f}, std = {v.std():.2f}")

# %%
fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.3, 1])
ax_kde, ax_strip, ax_coef = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

# 1. density of each class on LD1
bins = np.linspace(ld1.min(), ld1.max(), 40)
for name in CLASS_ORDER:
    v = ld1[labels == name]
    ax_kde.hist(v, bins=bins, color=CLASS_COLORS[name], alpha=0.35, density=True, edgecolor=SURFACE)
    sns.kdeplot(v, color=CLASS_COLORS[name], ax=ax_kde, label=name, linewidth=2)
ax_kde.axvline(threshold, color=INK, linestyle="--", linewidth=1.2)
ax_kde.text(threshold, ax_kde.get_ylim()[1] * 0.92, "  decision threshold", color=INK)
ax_kde.set(title="LDA – class distributions on the discriminant axis LD1", xlabel="", ylabel="Density")
ax_kde.legend()

# 2. every patient as a point on LD1 (jittered vertically)
rng = np.random.default_rng(RANDOM_STATE)
jitter = rng.uniform(-0.35, 0.35, len(ld1))
ypos = np.where(labels == "Malignant", 1, 0) + jitter
class_scatter(ax_strip, ld1, ypos, labels, "LDA – each patient projected onto LD1", "LD1 (discriminant score)", "")
ax_strip.axvline(threshold, color=INK, linestyle="--", linewidth=1.2)
ax_strip.set_yticks([0, 1], ["Benign", "Malignant"])
ax_strip.grid(axis="y", visible=False)
ax_strip.get_legend().remove()

# 3. which features drive LD1
coef = pd.Series(lda.scalings_[:, 0], index=X.columns)
top_coef = coef.reindex(coef.abs().sort_values().index[-15:])
ax_coef.barh(top_coef.index, top_coef.values, height=0.7,
             color=[BLUE if v > 0 else ORANGE for v in top_coef.values])
ax_coef.axvline(0, color=MUTED, linewidth=1)
ax_coef.set(title="Top 15 LDA weights (scalings)", xlabel="Weight on LD1  (← towards Malignant | towards Benign →)")
ax_coef.grid(axis="y", visible=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Observation:** on LD1 the two classes form two compact, almost non-overlapping humps – malignant on the negative side,
# benign on the positive side. A single number per patient is enough to classify about 96–97 % of them correctly.
# The Fisher ratio of LD1 (≈6.6) is more than twice that of PC1 (≈3.0), which is exactly what LDA optimises.
# *Note:* because radius, perimeter and area are almost perfectly correlated, their individual LDA weights are large and of
# opposite sign (they partly cancel), so the weights should be read as a group rather than one by one.

# %% [markdown]
# ## 5. Independent Component Analysis (ICA)
#
# ICA assumes the observed features are **linear mixtures of hidden, statistically independent source signals**
# (`X = S · Aᵀ`, where `S` are sources and `A` is the mixing matrix) and tries to "un-mix" them.
# FastICA first whitens the data (decorrelates it, like PCA) and then rotates it to make each component as
# **non-Gaussian** as possible (by the central limit theorem, mixtures look more Gaussian than their sources).
# Labels are not used, and the components have **no natural order** and arbitrary sign/scale.
#
# To compare fairly with PCA we extract the same number of components (the 95 % PCA count).

# %%
t0 = time.perf_counter()
ica = FastICA(n_components=n95, whiten="unit-variance", max_iter=2000, tol=1e-4, random_state=RANDOM_STATE)
X_ica = ica.fit_transform(X_std)
ica_time = time.perf_counter() - t0
print("Dimensions after ICA:", X_ica.shape)
print("Iterations to converge:", ica.n_iter_)
print("Mixing matrix A shape:", ica.mixing_.shape, "(features x components)")

ic_names = [f"IC{i+1}" for i in range(n95)]
ic_stats = pd.DataFrame({
    "Excess kurtosis": kurtosis(X_ica, axis=0),          # 0 for a Gaussian
    "Fisher ratio (class sep.)": [fisher_ratio(X_ica[:, i], y) for i in range(n95)],
}, index=ic_names)
pc_kurt = kurtosis(X_pca, axis=0)
print(f"\nMean |excess kurtosis|  ICA: {np.abs(ic_stats['Excess kurtosis']).mean():.2f}"
      f"   vs PCA: {np.abs(pc_kurt).mean():.2f}  -> ICA components are more non-Gaussian")
display(ic_stats.sort_values("Fisher ratio (class sep.)", ascending=False).round(3))

# max absolute correlation between different ICs (should be ~0)
ic_corr = np.corrcoef(X_ica.T)
print(f"Largest |correlation| between two different ICs: {np.abs(ic_corr - np.eye(n95)).max():.2e}")

# %%
order = ic_stats["Fisher ratio (class sep.)"].sort_values(ascending=False).index
fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharey=False)
for ax, name in zip(axes.ravel(), order):
    i = ic_names.index(name)
    b = np.linspace(X_ica[:, i].min(), X_ica[:, i].max(), 35)
    for cls in CLASS_ORDER:
        ax.hist(X_ica[labels == cls, i], bins=b, color=CLASS_COLORS[cls], alpha=0.6,
                edgecolor=SURFACE, linewidth=0.5, label=cls)
    ax.set_title(f"{name}", fontsize=11)
    ax.text(0.98, 0.95, f"kurtosis {ic_stats.loc[name, 'Excess kurtosis']:.1f}\n"
            f"Fisher {ic_stats.loc[name, 'Fisher ratio (class sep.)']:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    ax.grid(axis="x", visible=False)
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.suptitle("ICA – distribution of every independent component, by class (sorted by class separation)",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1.2, 1, 1]})
a, b = ic_names.index(order[0]), ic_names.index(order[1])
class_scatter(axes[0], X_ica[:, a], X_ica[:, b], labels,
              "ICA – the two most class-informative ICs", order[0], order[1])

# independence check: features are highly correlated, ICs are not
sns.heatmap(np.corrcoef(X_std[:, :n95].T), cmap=DIVERGING.reversed(), vmin=-1, vmax=1, ax=axes[1],
            xticklabels=False, yticklabels=False, cbar=False, square=True)
axes[1].set_title(f"Correlation of first {n95} original features")
sns.heatmap(ic_corr, cmap=DIVERGING.reversed(), vmin=-1, vmax=1, ax=axes[2], square=True,
            xticklabels=ic_names, yticklabels=ic_names, cbar_kws={"label": "Pearson r", "shrink": 0.8})
axes[2].set_title("Correlation between ICs (≈ identity)")
axes[2].tick_params(labelsize=8)
plt.tight_layout()
plt.show()

# mixing matrix: how each hidden source contributes to each observed feature
mix = pd.DataFrame(ica.mixing_, index=X.columns, columns=ic_names)[list(order)]
fig, ax = plt.subplots(figsize=(10, 9))
sns.heatmap(mix, cmap=DIVERGING.reversed(), center=0, ax=ax, linewidths=0.3, linecolor=SURFACE,
            cbar_kws={"label": "Mixing weight"})
ax.set_title("ICA mixing matrix A – contribution of each independent source to each feature")
ax.tick_params(axis="y", labelsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Observation:** the independent components are uncorrelated (the IC correlation matrix is the identity) and strongly
# non-Gaussian (high kurtosis – heavy tails / spikes), unlike the original features, which are highly inter-correlated.
# The mixing matrix shows that the most class-informative IC is a "size" source (it loads on radius, perimeter and area),
# while others isolate separate sources such as smoothness, symmetry or the measurement-error features.
# Only one or two ICs carry the diagnostic signal; the rest describe other independent "sources" of variation
# (e.g. texture, fractal dimension, measurement error), so class separation is spread out and weaker than with LDA.

# %% [markdown]
# ## 6. Comparison of PCA, LDA and ICA
#
# ### 6.1 Side-by-side visualisation (2-D for PCA/ICA, 1-D for LDA)

# %%
ica2 = FastICA(n_components=2, whiten="unit-variance", max_iter=2000, random_state=RANDOM_STATE)
X_ica2 = ica2.fit_transform(X_std)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
class_scatter(axes[0], X_pca[:, 0], X_pca[:, 1], labels,
              f"PCA  (unsupervised)\nFisher PC1 = {fisher_ratio(X_pca[:, 0], y):.2f}", "PC1", "PC2")
class_scatter(axes[1], ld1, ypos, labels,
              f"LDA  (supervised)\nFisher LD1 = {fisher_ratio(ld1, y):.2f}", "LD1", "")
axes[1].set_yticks([0, 1], ["Benign", "Malignant"]); axes[1].axvline(threshold, color=INK, ls="--", lw=1)
best_ic2 = max(fisher_ratio(X_ica2[:, 0], y), fisher_ratio(X_ica2[:, 1], y))
class_scatter(axes[2], X_ica2[:, 0], X_ica2[:, 1], labels,
              f"ICA  (unsupervised, 2 components)\nbest Fisher IC = {best_ic2:.2f}", "IC1", "IC2")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6.2 Quantitative comparison
# To judge how useful each reduced space is, a Logistic Regression classifier is trained on it using
# **5-fold stratified cross-validation**. Scaling and the reducer are inside the pipeline, so LDA never sees the labels of the test fold (no leakage).

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
clf = lambda: LogisticRegression(max_iter=5000)

def cv_acc(reducer=None):
    steps = [StandardScaler()] + ([reducer] if reducer is not None else []) + [clf()]
    return cross_val_score(make_pipeline(*steps), X, y, cv=cv, scoring="accuracy")

results = {
    "Original (30 features)": (30, cv_acc(), None),
    f"PCA ({n95} comps)": (n95, cv_acc(PCA(n95)), X_pca),
    "PCA (2 comps)": (2, cv_acc(PCA(2)), X_pca[:, :2]),
    "LDA (1 comp)": (1, cv_acc(LinearDiscriminantAnalysis(n_components=1)), X_lda),
    f"ICA ({n95} comps)": (n95, cv_acc(FastICA(n95, whiten="unit-variance", max_iter=2000, random_state=RANDOM_STATE)), X_ica),
    "ICA (2 comps)": (2, cv_acc(FastICA(2, whiten="unit-variance", max_iter=2000, random_state=RANDOM_STATE)), X_ica2),
}
rows = []
for name, (k_, scores, Z) in results.items():
    Zs = X_std if Z is None else Z
    rows.append({
        "Representation": name,
        "Dimensions": k_,
        "CV accuracy (mean)": scores.mean(),
        "CV accuracy (std)": scores.std(),
        "Silhouette (true labels)": silhouette_score(Zs, y),
        "Best 1-D Fisher ratio": max(fisher_ratio(Zs[:, i], y) for i in range(Zs.shape[1])),
    })
metrics = pd.DataFrame(rows).set_index("Representation")
display(metrics.style.format({"CV accuracy (mean)": "{:.2%}", "CV accuracy (std)": "{:.2%}",
                              "Silhouette (true labels)": "{:.3f}", "Best 1-D Fisher ratio": "{:.2f}"})
        .background_gradient(cmap=SEQUENTIAL, subset=["CV accuracy (mean)", "Silhouette (true labels)", "Best 1-D Fisher ratio"]))

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
names = ["PCA", "LDA", "ICA"]
colors = [BLUE, ORANGE, "#1baf7a"]

# (a) number of components
comp_counts = [n95, X_lda.shape[1], n95]
axes[0].bar(["Original"] + names, [30] + comp_counts, color=[MUTED] + colors, width=0.6)
for i, v in enumerate([30] + comp_counts):
    axes[0].text(i, v + 0.5, str(v), ha="center", color=INK)
axes[0].set(title="(a) Number of components / dimensions", ylabel="Dimensions")
axes[0].grid(axis="x", visible=False)

# (b) class separation (silhouette of the reduced space)
sil = [metrics.loc[f"PCA ({n95} comps)", "Silhouette (true labels)"],
       metrics.loc["LDA (1 comp)", "Silhouette (true labels)"],
       metrics.loc[f"ICA ({n95} comps)", "Silhouette (true labels)"]]
axes[1].bar(names, sil, color=colors, width=0.6)
for i, v in enumerate(sil):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", color=INK)
axes[1].set(title="(b) Class separation – silhouette score", ylabel="Silhouette (higher = better)")
axes[1].grid(axis="x", visible=False)

# (c) fit time
times = [pca_time * 1000, lda_time * 1000, ica_time * 1000]
axes[2].bar(names, times, color=colors, width=0.6)
for i, v in enumerate(times):
    axes[2].text(i, v * 1.02, f"{v:.1f} ms", ha="center", color=INK)
axes[2].set(title="(c) Fitting time on this machine", ylabel="Milliseconds")
axes[2].grid(axis="x", visible=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6.3 Classification accuracy vs number of components

# %%
ks = list(range(1, 16))
pca_curve = [cv_acc(PCA(k_)).mean() for k_ in ks]
ica_curve = [cv_acc(FastICA(k_, whiten="unit-variance", max_iter=2000, random_state=RANDOM_STATE)).mean() for k_ in ks]
lda_acc = metrics.loc["LDA (1 comp)", "CV accuracy (mean)"]
base_acc = metrics.loc["Original (30 features)", "CV accuracy (mean)"]

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ks, pca_curve, "-o", color=BLUE, markersize=7, markeredgecolor=SURFACE, label="PCA")
ax.plot(ks, ica_curve, "-s", color="#1baf7a", markersize=7, markeredgecolor=SURFACE, label="ICA")
ax.scatter([1], [lda_acc], s=140, marker="D", color=ORANGE, edgecolor=SURFACE, zorder=5, label="LDA (only 1 possible)")
ax.axhline(base_acc, color=MUTED, ls="--", lw=1)
ax.text(15.2, base_acc, "all 30\nfeatures", va="center", color=MUTED, fontsize=9)
ax.annotate(f"LDA: {lda_acc:.1%} with just 1 component", xy=(1, lda_acc), xytext=(1.4, lda_acc + 0.0085),
            arrowprops=dict(arrowstyle="->", color=MUTED), color=INK, va="bottom")
ax.set(title="Logistic Regression CV accuracy vs number of components", xlabel="Number of components",
       ylabel="5-fold CV accuracy", xticks=ks, ylim=(None, 0.99))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
print("PCA accuracy with 1 component: %.2f%%, ICA with 1 component: %.2f%%, LDA with 1 component: %.2f%%"
      % (pca_curve[0] * 100, ica_curve[0] * 100, lda_acc * 100))

# %% [markdown]
# ### 6.4 Comparative analysis table

# %%
comparison = pd.DataFrame({
    "PCA": ["Unsupervised", "Maximum variance", "No", "Principal components", "Data compression, noise reduction",
            f"{X.shape[1]} → {n95}", f"smallest k keeping 95% variance ({pca.explained_variance_ratio_.sum():.1%})",
            f"{metrics.loc[f'PCA ({n95} comps)', 'CV accuracy (mean)']:.2%}",
            f"{metrics.loc[f'PCA ({n95} comps)', 'Silhouette (true labels)']:.3f}",
            "Ordered by variance, orthogonal, interpretable loadings"],
    "LDA": ["Supervised", "Maximum class separation", "Yes", "Discriminant components", "Classification",
            f"{X.shape[1]} → {X_lda.shape[1]}", "max = classes − 1",
            f"{metrics.loc['LDA (1 comp)', 'CV accuracy (mean)']:.2%}",
            f"{metrics.loc['LDA (1 comp)', 'Silhouette (true labels)']:.3f}",
            "Best separation with a single axis"],
    "ICA": ["Unsupervised", "Statistical independence", "No", "Independent components", "Signal processing (blind source separation)",
            f"{X.shape[1]} → {n95}", "chosen by user (set equal to PCA here)",
            f"{metrics.loc[f'ICA ({n95} comps)', 'CV accuracy (mean)']:.2%}",
            f"{metrics.loc[f'ICA ({n95} comps)', 'Silhouette (true labels)']:.3f}",
            "Unordered, arbitrary sign/scale, non-Gaussian sources"],
}, index=["Approach", "Primary objective", "Uses class labels", "Main output", "Common applications",
          "Dimensions (this lab)", "How the number of components is set", "CV accuracy (Logistic Reg.)",
          "Silhouette score", "Result on this dataset"])
comparison.index.name = "Parameter"
display(comparison)

# %% [markdown]
# ### 6.5 Summary of results

# %%
print("=" * 64)
print(f"Original dataset dimensions : {X.shape}")
print(f"PCA reduced dimensions      : {X_pca.shape}  ({pca.explained_variance_ratio_.sum():.1%} variance)")
print(f"LDA reduced dimensions      : {X_lda.shape}")
print(f"ICA reduced dimensions      : {X_ica.shape}")
print("-" * 64)
best = metrics.drop("Original (30 features)")["Silhouette (true labels)"].idxmax()
print(f"Best class separation (silhouette): {best}")
print(f"Fisher ratio  LD1 = {fisher_ratio(ld1, y):.2f} | PC1 = {fisher_ratio(X_pca[:, 0], y):.2f} | "
      f"best IC = {ic_stats['Fisher ratio (class sep.)'].max():.2f}")
print("=" * 64)

# %% [markdown]
# ## 7. Analysis and Discussion
#
# ### Q1. What is dimensionality reduction, and why is it important in machine learning?
# Dimensionality reduction transforms data with many features into a smaller set of new features that keeps most of the
# useful information. It matters because:
# - **Curse of dimensionality** – with many features, data becomes sparse and models need far more samples to generalise.
# - **Redundancy** – correlated features (here 21 feature pairs have |r| > 0.9, e.g. radius/perimeter/area) add no new information.
# - **Overfitting & noise** – fewer, more informative features reduce variance and noise.
# - **Speed & storage** – smaller inputs train and predict faster.
# - **Visualisation** – humans can only look at 2–3 dimensions; projections like PC1–PC2 or LD1 make structure visible.
#
# In this lab PCA compressed 30 features into 10 while keeping ~95 % of the variance, with no loss in classification accuracy.
#
# ### Q2. Fundamental differences between PCA, LDA and ICA
# | | PCA | LDA | ICA |
# |---|---|---|---|
# | Learning type | Unsupervised | Supervised | Unsupervised |
# | Objective | Maximise variance | Maximise between-class / within-class scatter | Maximise statistical independence (non-Gaussianity) |
# | Uses statistics up to | 2nd order (covariance) | 2nd order (class means & covariances) | Higher order (kurtosis, negentropy) |
# | Components | Orthogonal, ordered by variance | ≤ C − 1, ordered by discriminative power | Not orthogonal in feature space, no order, arbitrary sign/scale |
# | Max components | min(n, p) | C − 1 (= 1 here) | ≤ p, chosen by user |
# | Key assumption | Directions of large variance are important | Gaussian classes with shared covariance | Data are a linear mix of independent non-Gaussian sources |
#
# ### Q3. Why does PCA focus on maximum variance rather than class separation?
# PCA is unsupervised – it never sees labels, so it cannot know what "class separation" is. The only thing it can measure is the
# spread of the data. Mathematically, the direction that maximises the projected variance is the top eigenvector of the
# covariance matrix, and that same direction also minimises reconstruction error, which makes PCA ideal for compression.
# High variance often (but not always) coincides with class differences: here PC1 does separate the classes reasonably
# because tumour size dominates both the variance and the diagnosis, but PC2 (2nd-highest variance) contributes little to separation.
# If the class difference lay in a low-variance direction, PCA could discard it.
#
# ### Q4. How does LDA use class labels during dimensionality reduction?
# LDA uses the labels to compute:
# - the **within-class scatter** $S_W = \sum_c \sum_{x\in c}(x-\mu_c)(x-\mu_c)^T$ (how spread each class is), and
# - the **between-class scatter** $S_B = \sum_c n_c(\mu_c-\mu)(\mu_c-\mu)^T$ (how far the class means are apart).
#
# It then finds the projection $w$ maximising Fisher's criterion $J(w) = \dfrac{w^T S_B w}{w^T S_W w}$, i.e. the eigenvectors of
# $S_W^{-1}S_B$. Because $S_B$ has rank C − 1, there are at most C − 1 = **1** useful component for this binary problem. The labels thus
# decide *which* direction is kept: the one where class means are far apart and each class is tight.
#
# ### Q5. Why does ICA try to find statistically independent components?
# ICA models the observations as mixtures of hidden independent sources (the classic "cocktail-party problem": several microphones
# each record a mix of several speakers). Uncorrelatedness (what PCA gives) is not enough to un-mix them — any rotation of
# whitened data is still uncorrelated. Independence is a much stronger condition that uses higher-order statistics, and by the
# central limit theorem a mix of sources is "more Gaussian" than the sources themselves. So by maximising non-Gaussianity
# (kurtosis / negentropy), ICA recovers the original, meaningful sources. In this lab, the ICs show high kurtosis and zero
# correlation, confirming they are independent, non-Gaussian signals.
#
# ### Q6. Which technique gives better class separation for this dataset?
# **LDA.** Evidence from the results above:
# - **Fisher ratio:** LD1 ≈ 6.6, vs ≈ 3.0 for PC1 and < 1 for the best of the 10 ICs.
# - **Silhouette score:** LDA ≈ 0.68, vs ≈ 0.31 for the 10-D PCA space and ≈ 0.11 for the 10-D ICA space.
# - **Accuracy with one component:** LDA ≈ 97 % vs ≈ 91 % for one PCA or one ICA component (a single IC is just the
#   whitened PC1, so the two are identical at k = 1).
# - **Visualisation:** on LD1 the malignant and benign patients form two almost non-overlapping groups.
#
# This is expected: LDA is the only method that *uses the diagnosis labels* and directly optimises separation. PCA comes second
# because its main variance direction happens to align with tumour size. ICA is the weakest for separation because independence
# has nothing to do with the classes – the diagnostic signal is split across a few ICs. With enough components (≈10) all three
# reach similar classifier accuracy (~97–98 %), so PCA/ICA are still valid preprocessing steps; but for a compact, label-aware
# representation LDA is clearly best.
#
# ### Q7. Real-world applications
# **PCA**
# - Image compression and face recognition (*Eigenfaces*).
# - Noise reduction and preprocessing before clustering or regression.
# - Genomics – summarising thousands of gene-expression values; finance – risk factors in stock portfolios.
# - Visualising high-dimensional patient data in 2-D.
#
# **LDA**
# - Medical diagnosis (e.g. malignant vs benign, disease vs healthy) and credit-risk scoring.
# - Face recognition (*Fisherfaces*), speech/speaker recognition.
# - Feature extraction before a classifier when labels are available.
#
# **ICA**
# - Blind source separation – separating voices in audio (cocktail-party problem).
# - Biomedical signals – removing eye-blink / heartbeat artefacts from EEG, separating maternal and foetal ECG, fMRI brain networks.
# - Finance – finding independent hidden factors driving stock returns; image feature extraction and telecommunications.
#
# ### Conclusion
# - **PCA** is the best general-purpose compressor: 30 → 10 features with ~95 % variance retained, ordered and interpretable components.
# - **LDA** gives the best class separation with a single component, because it is supervised – ideal for classification tasks.
# - **ICA** produces uncorrelated, non-Gaussian, independent components; it is excellent for discovering hidden sources and separating signals, but not designed for class separation.
#
# The right choice depends on the goal: *compression → PCA, classification → LDA, source separation → ICA.*
