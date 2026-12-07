# Lab 5 - Single Layer Perceptron
# run: streamlit run Olivia_534_Lab5.py
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Lab 5 - Single Layer Perceptron", layout="wide")


# perceptron
class Perceptron:
    def __init__(self, n_inputs, lr=0.1, epochs=20):
        self.w = np.zeros(n_inputs)
        self.b = 0.0
        self.lr = lr
        self.epochs = epochs
        self.history = []        # per-epoch log
        self.converged_at = None

    def predict(self, X):
        # step activation
        return (X @ self.w + self.b >= 0).astype(int)

    def fit(self, X, y):
        for epoch in range(1, self.epochs + 1):
            errors = 0
            for xi, target in zip(X, y):
                error = target - self.predict(xi)
                # learning rule
                self.w = self.w + self.lr * error * xi
                self.b = self.b + self.lr * error
                errors += int(error != 0)
            self.history.append([epoch, errors, *self.w, self.b])
            if errors == 0:          # stop when no errors
                self.converged_at = epoch
                break
        return self


def history_df(model):
    cols = ["Epoch", "Errors"] + [f"w{i+1}" for i in range(len(model.w))] + ["bias"]
    return pd.DataFrame(model.history, columns=cols)


# plots
def boundary_plot(model, X, y, title, xlabel, ylabel, names=("Class 0", "Class 1")):
    fig, ax = plt.subplots(figsize=(5, 4))
    pad = 0.2
    x1 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 200)
    x2 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 200)
    xx, yy = np.meshgrid(x1, x2)
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#cfe0f6", "#fbd9c6"])   # shaded regions
    for cls, color in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.scatter(X[y == cls, 0], X[y == cls, 1], color=color, s=60, edgecolor="white", label=names[cls])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    return fig


def training_plots(model):
    h = history_df(model)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(h["Epoch"], h["Errors"], "o-", color="tab:red")
    axes[0].set(title="Errors per epoch", xlabel="Epoch", ylabel="Misclassified")
    for c in h.columns[2:]:
        axes[1].plot(h["Epoch"], h[c], "o-", label=c)
    axes[1].set(title="Weights and bias per epoch", xlabel="Epoch")
    axes[1].legend()
    plt.tight_layout()
    return fig


# gate data
X_GATE = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
GATES = {
    "AND": np.array([0, 0, 0, 1]),
    "OR": np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "XOR": np.array([0, 1, 1, 0]),
}


def show_gate(gate, lr, epochs):
    y = GATES[gate]
    model = Perceptron(2, lr, epochs).fit(X_GATE, y)
    pred = model.predict(X_GATE)
    acc = (pred == y).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("w1", f"{model.w[0]:.2f}")
    c2.metric("w2", f"{model.w[1]:.2f}")
    c3.metric("Bias", f"{model.b:.2f}")
    c4.metric("Accuracy", f"{acc:.0f}%")

    if model.converged_at:
        st.success(f"Converged at epoch {model.converged_at}")
    else:
        st.error(f"Did not converge in {epochs} epochs")

    left, right = st.columns(2)
    with left:
        table = pd.DataFrame({"x1": X_GATE[:, 0], "x2": X_GATE[:, 1], "Actual": y, "Predicted": pred})
        table["Correct"] = np.where(table["Actual"] == table["Predicted"], "Yes", "No")
        st.write("Truth table")
        st.dataframe(table, hide_index=True)
    with right:
        st.pyplot(boundary_plot(model, X_GATE.astype(float), y, f"{gate} decision boundary", "x1", "x2"))

    st.pyplot(training_plots(model))
    with st.expander("Weight updates per epoch"):
        st.dataframe(history_df(model).round(3), hide_index=True)
    return model, acc


# sidebar
st.sidebar.title("Settings")
lr = st.sidebar.slider("Learning rate", 0.01, 1.0, 0.1, 0.01)
epochs = st.sidebar.slider("Max epochs", 5, 100, 20)
st.sidebar.write("Update rule:")
st.sidebar.latex(r"w = w + \eta (t - y) x")
st.sidebar.latex(r"b = b + \eta (t - y)")

st.title("Lab 5: Single Layer Perceptron")
tab1, tab2, tab3, tab4 = st.tabs(["AND / OR / NAND", "XOR", "Comparison", "Women's health"])

# AND / OR / NAND
with tab1:
    gate = st.radio("Gate", ["AND", "OR", "NAND"], horizontal=True)
    show_gate(gate, lr, epochs)

# XOR
with tab2:
    show_gate("XOR", lr, epochs)
    st.subheader("Why XOR fails")
    st.write("""
- A single perceptron can only draw one straight line.
- In XOR the 1s sit on opposite corners, so no single line can split them from the 0s.
- At least one input is always wrong, so the errors never reach 0 and the weights keep swinging.
- Best a single line can do is 75% (3 out of 4).
- A hidden layer (multi-layer perceptron) is needed to solve it.
""")

# comparison
with tab3:
    rows = []
    for g, y in GATES.items():
        m = Perceptron(2, lr, epochs).fit(X_GATE, y)
        rows.append({
            "Logic Gate": g,
            "Linearly Separable": "No" if g == "XOR" else "Yes",
            "Accuracy (%)": (m.predict(X_GATE) == y).mean() * 100,
            "Epochs": str(m.converged_at) if m.converged_at else f">{epochs}",
            "SLP Learning Outcome": "Converges" if m.converged_at else "Does not converge to a perfect solution",
        })
    comp = pd.DataFrame(rows)
    st.dataframe(comp, hide_index=True)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(comp["Logic Gate"], comp["Accuracy (%)"], color=["tab:blue"] * 3 + ["tab:orange"])
    ax.set(title="Accuracy per gate", ylabel="Accuracy (%)", ylim=(0, 110))
    st.pyplot(fig)

# dataset
with tab4:
    st.header("Gestational diabetes risk screening")
    st.write("Predict whether a pregnant woman is **high risk (1)** or **low risk (0)** "
             "from her fasting glucose and BMI.")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdm_risk_dataset.csv")
    data = pd.read_csv(path)
    feats = ["Fasting_Glucose", "BMI"]
    X = data[feats].values.astype(float)
    y = data["High_Risk"].values

    # scale to 0-1
    xmin, xmax = X.min(axis=0), X.max(axis=0)
    Xn = (X - xmin) / (xmax - xmin)

    X_tr, X_te, y_tr, y_te = train_test_split(Xn, y, test_size=0.25, random_state=42, stratify=y)
    model = Perceptron(2, lr, max(epochs, 50)).fit(X_tr, y_tr)
    tr_acc = (model.predict(X_tr) == y_tr).mean() * 100
    te_acc = (model.predict(X_te) == y_te).mean() * 100

    left, right = st.columns(2)
    with left:
        st.write("Dataset (16 patients)")
        st.dataframe(data, hide_index=True)
    with right:
        st.pyplot(boundary_plot(model, Xn, y, "Decision boundary", "Fasting glucose (scaled)",
                                "BMI (scaled)", names=("Low risk", "High risk")))

    c1, c2, c3 = st.columns(3)
    c1.metric("Train accuracy", f"{tr_acc:.0f}%")
    c2.metric("Test accuracy", f"{te_acc:.0f}%")
    c3.metric("Converged at epoch", model.converged_at or "No")
    st.write(f"Final weights: glucose = {model.w[0]:.3f}, BMI = {model.w[1]:.3f}, bias = {model.b:.3f}")
    st.pyplot(training_plots(model))

    st.subheader("Try a prediction")
    a, b = st.columns(2)
    glucose = a.number_input("Fasting glucose (mg/dL)", 60.0, 200.0, 95.0)
    bmi = b.number_input("BMI", 15.0, 50.0, 26.0)
    x_new = (np.array([glucose, bmi]) - xmin) / (xmax - xmin)
    if model.predict(x_new.reshape(1, -1))[0] == 1:
        st.warning("High risk")
    else:
        st.success("Low risk")
