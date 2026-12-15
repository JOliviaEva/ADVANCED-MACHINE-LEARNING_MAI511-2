# Lab 4 – Analysis & Discussion

**My results (569 patients, 30 features):**
- PCA: 30 → 10 features, 95.2 % variance, accuracy 97.7 %, silhouette 0.31
- LDA: 30 → 1 feature, accuracy 96.8 %, silhouette 0.68, Fisher ratio 6.58
- ICA: 30 → 10 features, accuracy 97.5 %, silhouette 0.11, best IC Fisher ratio 0.79

---

## Q1. What is dimensionality reduction and why does it matter?
It shrinks many features into fewer new ones while keeping the useful information.
- Too many features makes data sparse and models overfit.
- Correlated features (radius, perimeter, area) repeat the same info.
- Fewer features means faster training and easier plotting.

Here, PCA cut 30 features to 10 with almost no loss in accuracy.

## Q2. How do PCA, LDA and ICA differ?

| | PCA | LDA | ICA |
|---|---|---|---|
| Labels used? | No | Yes | No |
| Goal | Maximum variance | Maximum class separation | Independent components |
| Components | Ordered, orthogonal | At most classes − 1 | No order |

## Q3. Why does PCA focus on variance?
It never sees the labels, so all it can measure is how spread out the data is. The max-variance direction also loses the least information when compressing.
Here PC1 is basically tumour size, so it separates the classes fairly well. But if a class difference lies in a low-variance direction, PCA can throw it away.

## Q4. How does LDA use the labels?
It uses them to measure two things: how spread out each class is (within-class scatter) and how far apart the class means are (between-class scatter). Then it picks the direction that makes the means far apart and each class tight.
With 2 classes this gives only 1 component.

## Q5. Why does ICA look for independent components?
ICA assumes the data is a mix of hidden independent sources, like several voices recorded by several microphones. Being uncorrelated (PCA) isn't enough to un-mix them, but independence is. Mixtures look more Gaussian than their sources, so ICA maximises non-Gaussianity to recover them.
In the lab the ICs had high kurtosis and almost zero correlation between them.

## Q6. Which gives the best class separation?
**LDA.**

| | PCA | LDA | ICA |
|---|---|---|---|
| Fisher ratio | 2.97 | **6.58** | 0.79 |
| Silhouette | 0.31 | **0.68** | 0.11 |

It's the only method that uses the diagnosis labels, and it does it with just 1 component. PCA is second because tumour size drives both variance and diagnosis. ICA is last because independence has nothing to do with the classes.
With about 10 components all three reach roughly the same accuracy (~97–98 %), so PCA and ICA are still fine as preprocessing.

## Q7. Real-world applications
- **PCA:** image compression, face recognition (Eigenfaces), gene expression, noise reduction.
- **LDA:** medical diagnosis, credit scoring, face recognition (Fisherfaces).
- **ICA:** separating mixed audio, removing eye-blink noise from EEG, fMRI analysis.

## Conclusion
- PCA is best for compression.
- LDA is best for classification.
- ICA is best for separating hidden sources.
