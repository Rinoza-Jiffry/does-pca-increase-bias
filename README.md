# Does PCA Increase Bias? A Spectral Analysis

> *"95% variance explained" but did you keep the signal?"*

A rigorous empirical and theoretical investigation into **when PCA silently discards predictive signal**, using the Wisconsin Breast Cancer dataset and a synthetic spiked-covariance experiment.

---

## What This Notebook Proves

### 1 · PCA introduces irreducible bias
The true coefficient vector $\beta^{\ast}$ decomposes as $\beta^{\ast} = \beta_\parallel + \beta_\perp$. After truncation at $k$ components, $\beta_\perp$ is **permanently lost**. The resulting prediction bias is:

$$\text{Bias}^2 = \beta_\perp^\top \Sigma \, \beta_\perp = \sum_{i=k+1}^{p} \lambda_i \, (\mathbf{v}_i^\top \beta^*)^2$$

At **k = 10** (capturing 95.16% of variance in X), this term is non-negligible on the breast cancer dataset.

### 2 · That bias is invisible in variance-explained metrics
11 features with |correlation| > 0.58 with the malignancy label sit in PCA's **dangerous zone** weakly represented by the top-10 PCs despite the scree plot looking clean. Worst concave points, worst perimeter, and mean concave points all carry |r| > 0.75 with the target, yet PCA quietly discards them.

### 3 · Ridge is theoretically preferable to PCA — unless signal aligns with variance
Ridge applies a smooth spectral filter $\lambda_i / (\lambda_i + \alpha)$. PCA applies a binary mask. The difference matters most in the settings where you can't inspect every feature loading.

### 4 · PCA wins when its assumption holds
In a spiked-covariance experiment where the true signal lives exactly in the top 3 eigenvectors, PCA matches the signal subspace perfectly and outperforms Ridge. The lesson: PCA is **conditionally correct**, not universally wrong.

---

## Notebook Structure

| Section | What it shows |
|---|---|
| Eigenvalue Spectrum | Spiked structure of the breast cancer covariance; where k=10 truncates |
| Bias Decomposition | $\|\beta_\perp\|^2$ and $\beta_\perp^\top \Sigma \beta_\perp$ as a function of k |
| Dangerous Zone Scatter | PCA representation strength vs. correlation with y per feature |
| PCA vs Ridge | Hard truncation vs. soft shrinkage on the bias variance curve |
| Spiked Covariance | Controlled experiment where PCA is the right choice |

---

## Key Visualisations

- **Scree plot** with cumulative variance overlay and truncation shading
- **Bias decay curves** — L2 and spectral bias vs. k on the same axes
- **Signal vs. representation scatter** - the "dangerous zone" plot showing which features PCA discards despite high predictive value
- **Bias–variance curves** for PCA (log-loss vs k) and Ridge (MSE vs α) side by side
- **Spiked experiment** — CV-MSE curves where PCA correctly recovers the signal subspace

---

## Setup

```bash
pip install numpy pandas matplotlib scikit-learn
```

Then open `PCA.ipynb` and run all cells top to bottom.

---

## The Core Takeaway

PCA is not universally bad. It is **conditionally correct**: it works when high-variance directions coincide with high-signal directions. Use it deliberately, not as a default preprocessing step and never trust a scree plot alone to tell you whether the truncated directions carried signal about $y$.
