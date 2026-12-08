# DS 4021 — Final Exam Study Guide

Source: `luca-sambat2024/DS-4021` (15 lecture notebooks, 8 lab notebooks, `coding_test_DS4021.ipynb`, `final-exam-syntax-reference.pdf`).
Reference code in Part C was executed and checked in a sandbox (PyTorch 2.15, scikit-learn). Code copied from the repo is marked **[repo]**; where repo code contains an error, it is flagged **[BUG]** and corrected (full list: Appendix B).

---

## 0. Exam map and strategy

| Exam item | Type | What is graded | Where in this guide |
|---|---|---|---|
| Q1, Q2 | Theory | Develop and explain course concepts | Part A (A1–A8), practice set A9 |
| Q3, Q4 | Code understanding | Explain given code overall and line/block level | Part B |
| Q5 | Code implementation | Write correct, readable code for an algorithm defined in the question | Part C |

Facts inferred from `final-exam-syntax-reference.pdf` (the sheet handed out with the exam):
- It supplies **syntax, not algorithms**: "Use the question's definitions, label convention, formulas, and requested algorithm."
- Q5 is PyTorch-centric: tensor creation, shapes/indexing, `@`/`*`, `torch.sign`, `torch.argmax(P, dim=1)`, `torch.clamp`, `nn.Module` + `nn.Linear/ReLU/Sigmoid/Softmax/Dropout/BatchNorm1d/ModuleList`, `nn.MSELoss/BCELoss`, custom `CategoricalCrossEntropy`, `TensorDataset/DataLoader`, `optim.SGD/Adam`, `zero_grad/backward/step`, `requires_grad`, `.grad.zero_()`, `torch.no_grad()`, `model.train()/eval()`.
- The sheet states "Follow the question's rule for ties or zero scores" → expect a perceptron/SVM/kernel-perceptron-type question where **label convention** ($\{-1,+1\}$ vs $\{0,1\}$) and **sign(0)=0** matter.
- `(n,)` vs `(n,1)` shape warning → expect shape-sensitive code (`y.reshape(-1,1)`, broadcasting to `(n,n)`).
- `train()/eval()` "do not themselves enable or disable gradient tracking" → `torch.no_grad()` is separate.
- sklearn imports listed cover: preprocessing, imputation, feature selection, `Pipeline`, `ColumnTransformer`, CV tools, linear models, `PCA/KernelPCA/PLSRegression/TSNE/UMAP`, `LinearSVC/SVC/SVR/KernelRidge/MLP*`, trees/ensembles, `KMeans/DBSCAN/Agglomerative/GaussianMixture`, `linkage/dendrogram/fcluster`, all clustering/regression/classification metrics.

**Master rule (L1, L2):** *Split first. Learn from train. Apply to holdout.* Every "does this leak?" question reduces to: *what is learned from data, and which observations influenced it?*

**Prerequisite (coding_test_DS4021):** Python classes/inheritance, `Pipeline` + `ColumnTransformer` + `StandardScaler` + `LinearRegression`, `train_test_split`, `r2_score`, `KNeighborsClassifier` with tuned $k$. See Appendix B for errors in the stored attempt.

### Topic → source map

| Topic | Repo files |
|---|---|
| Feature wrangling, leakage, pipelines | L01, L05-PCA |
| Evaluation, CV, nested CV | L02 |
| PyTorch tensors, autograd, SGD regression, ridge | L03, L04 |
| Perceptron, linear SVM, hinge | L05-SVM |
| Kernel SVM, Kernel PCA, KRR, kernel perceptron | L06, L07 |
| MLP, `nn.Module`, losses, optimizers, DataLoader | L08, L09, Lab 4, Lab 5 |
| Early stopping, dropout, weight decay, BatchNorm | L10, Lab 6 |
| Bagging, RF, boosting | L11, L12, Lab 7 |
| PLS, PCR | Lab 1 |
| SVR | Lab 2 |
| t-SNE, UMAP | Lab 3 |
| Autoencoders | Lab 6 |
| K-means, GMM, hierarchical, DBSCAN, validation | L13, L14, L15, Lab 8 |

---

# PART A — THEORY (Q1, Q2)

## A1. Feature wrangling and data leakage (L01)

### A1.1 Core definitions
- **Fixed transformation:** no parameters estimated from data (e.g. `np.log1p`, divide by 255, polynomial expansion of a fixed degree). May be applied before splitting.
- **Fitted transformation:** parameters estimated from the sample. Must be fit on **train only**, then applied to holdout.

| Step | Learned from training data |
|---|---|
| Mean/median imputation | training mean / median |
| Missingness indicator | which columns had missing values |
| StandardScaler | $\mu,\sigma$ per feature |
| MinMaxScaler | min, max |
| RobustScaler | median, IQR |
| Quantile binning / `KBinsDiscretizer` / `QuantileTransformer` | cut points / empirical CDF |
| Yeo–Johnson `PowerTransformer` | $\lambda$ |
| `SelectKBest`, `RFE`, `SelectFromModel` | surviving features |
| Model | parameters |
| PCA | mean, components |
| Target scaler (Lab 5) | $\mu_y,\sigma_y$ of train fold |

- `fit` on train, `transform` on train and holdout. Fitting a second scaler on holdout is wrong: holdout would then not have been processed by the same function the model saw.
- After `StandardScaler.fit(X_train)`: train has mean exactly 0, SD 1; holdout has mean ≈ 0 only (answer **B** in the L01 exercise).
- `PolynomialFeatures(degree=2)` on $[a,b]$ → $[1,a,b,a^2,ab,b^2]$. Fixed → splitting after is legal. `QuantileTransformer` is fitted → splitting after is **wrong** (L01 "which case is wrong?" answer: B).

### A1.2 Numeric transforms
- Log / sqrt: compress right tails (income). Power (Yeo–Johnson): fitted $\lambda$. Clipping/winsorizing: caps extremes.
- `log1p` is fixed; Yeo–Johnson with `standardize=False` is fitted.

### A1.3 Categorical encoding
- **Nominal** (no order; region) → `OneHotEncoder`. Ordinal-encoding a nominal variable imposes a false order/distance (L01 "what is wrong?").
- **Ordinal** (Low<Medium<High) → `OrdinalEncoder(categories=[["Low","Medium","High"]])`; the category list must be given explicitly or order is alphabetical (High<Low<Medium — wrong).
- `ColumnTransformer([(name, transformer, columns), ...], remainder="passthrough"|"drop")`. Each tuple needs **three** elements. **[BUG]** the commented-out repo cell omits the tuple parentheses.

### A1.4 Imputation
| Method | Notes |
|---|---|
| Deletion (`dropna`) | loses data; biased if missingness systematic (L01: dropping NaN rows shrinks the sample sharply) |
| Mean | sensitive to skew/outliers |
| Median | robust; preferred for skewed `income` |
| Model-based (`KNNImputer`, iterative) | uses other features; also fitted |
| `SimpleImputer(add_indicator=True)` | appends binary missingness columns |

Wrong: `X["income"].fillna(X["income"].median())` before `train_test_split` — median uses holdout rows. Right: `imp.fit(X_train)`; `imp.transform(X_train / X_holdout)` (or put in a `Pipeline`).

### A1.5 Scaling
$$z=\frac{x-\mu}{\sigma},\qquad x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}},\qquad x'=\frac{x-\mathrm{median}}{\mathrm{IQR}}$$
- **Scale-sensitive:** k-NN, k-means, SVM, PCA, neural nets, regularized (ridge/lasso/logistic) regression, GMM/hierarchical with Euclidean distance, t-SNE/UMAP.
- **Scale-insensitive:** decision trees, random forests, gradient boosting (splits depend on order, not magnitude).
- Outliers: `RobustScaler` least affected; `MinMaxScaler` most affected. "Least influenced" ≠ automatically best (information about extremity is discarded).
- PCA on unscaled data: first PC dominated by the feature with the largest units (L05-PCA: feature ×100 dominates). Standardized PCA ≡ PCA on the **correlation** matrix; unstandardized ≡ **covariance** matrix. PCA centers automatically in sklearn.
- K-means on a ×100 feature: that axis dominates distances (L13).
- Lab 8 Part 1: scaling changes cluster sizes; `Assault` has the largest scale and dominates unscaled complete-linkage.

### A1.6 Engineering vs selection vs reduction
- **Engineering:** create features (polynomial, ratios, bins).
- **Selection:** keep a subset of original columns.
- **Dimensionality reduction:** create new columns as combinations (PCA, PLS, AE).

### A1.7 Feature selection families
| Family | Idea | Example (sklearn) | Cost |
|---|---|---|---|
| Filter | score each feature independently of final model | `SelectKBest(f_classif, k=20)`; correlation; ANOVA F; $\chi^2$; mutual information | cheap; misses jointly-useful weak features |
| Wrapper | evaluate subsets by model performance | forward/backward selection, `RFE(LogisticRegression(), n_features_to_select=20)` | expensive (refits) |
| Embedded | selection during fitting | L1 logistic/Lasso (`SelectFromModel`), tree importances | moderate |

- $m\gg N$ (genes, voxels): selection tempting and dangerous.

### A1.8 The leakage demo (L01 §5)
$N=80$, $m=5000$ random predictors, random binary $y$ ($X\perp y$). Honest accuracy ≈ 50 %.
- Select top-20 features with `SelectKBest` on **all** data, then split → holdout accuracy far above chance (spurious). Holdout labels influenced which features were chosen.
- Correct: split → `selector.fit_transform(X_train, y_train)` → `selector.transform(X_holdout)` → fit classifier on selected train → score on selected holdout.
- **[BUG]** repo's "correct" cell fits `model_correct` on all 5000 raw columns (`X_train_c`) and never uses `X_selected_correct` / `X_selected_test`. Correct version in Appendix B.

### A1.9 Leak-detection exercises (L01 §8.1) — answers
| Snippet | Verdict |
|---|---|
| A: `StandardScaler().fit_transform(X)` then split | Leak (scaler saw holdout) |
| B: `np.log1p` applied separately to train and holdout | **No leak** (fixed transform) |
| C: median computed on `X_train["age"]`, applied to both | Correct |
| D: `SelectKBest.fit_transform(X, y)` then split | Leak (selection used holdout labels) |

### A1.10 Pipeline
```python
Pipeline([("imputer", SimpleImputer(strategy="median")),
          ("scaler",  RobustScaler()),
          ("selector",SelectKBest(f_classif, k=5)),
          ("classifier", LogisticRegression())])
```
- Order: **missingness → scaling → feature selection → model.**
- Benefits: one `fit`/`predict`; hyper-parameters of any stage searchable via `stepname__param`; prevents leakage inside CV (every step refit on the fitting folds only).
- Entire pipeline = "the model".

---

## A2. Model evaluation and selection (L02)

### A2.1 Terminology (adapted from Raamana)
| Term | Meaning | Conventional name |
|---|---|---|
| Training set | all data available for learning | train |
| Reporting set | untouched; used once for final performance | test |
| Fitting set | inside training; estimates parameters | train (inner) |
| Tuning set | inside training; chooses hyper-parameters/models | validation |

**Contract:** the reporting set must not influence preprocessing, features, model family, hyper-parameters, thresholds, or any decision. *A dataset's role is determined by how it is used.* Looking at the reporting score and then revising turns it into tuning data.

**Parameters** are estimated in fitting (coefficients, imputation medians). **Hyper-parameters** control fitting ($k$, $C$, $\lambda$, `k` in SelectKBest, imputation strategy, depth) and can sit in **any pipeline stage**. Hyper-parameter selection **is learning**.

### A2.2 Metrics
Regression:
$$R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2},\quad \mathrm{MSE}=\frac1n\sum(y_i-\hat y_i)^2,\quad \mathrm{MAE}=\frac1n\sum|y_i-\hat y_i|,\quad r=\mathrm{corr}(y,\hat y)$$
- Report >1 metric; MAE has outcome units; $r$ ignores bias/scale (high $r$ with bad predictions possible). $R^2$ on holdout can be negative.

Classification (confusion matrix rows = actual):

|  | Pred + | Pred − |
|---|---|---|
| Actual + | TP | FN |
| Actual − | FP | TN |

$$\text{Precision}=\frac{TP}{TP+FP},\ \text{Recall}=\text{TPR}=\frac{TP}{TP+FN},\ \text{FPR}=\frac{FP}{FP+TN},\ F_1=\frac{2TP}{2TP+FP+FN}$$
- Accuracy misleading under imbalance (cardiovascular data: rare events) → use ROC-AUC (0.5 = chance, 1 = perfect; threshold-free, needs `predict_proba[:, -1]`) and $F_1$.
- Chance baseline for $K$ balanced classes $=1/K$ (Lab 7: 9 classes → 11.1 %; models at 61–68 %).

### A2.3 One split is one estimate
Different `random_state` → different $R^2$/AUC. Resample to see the spread.

### A2.4 Cross-validation
| Scheme | Description |
|---|---|
| $K$-fold | split into $K$ folds; train on $K-1$, evaluate on 1; average $\frac1K\sum_k M_k$. $K=5$ or $10$ typical. Each point reported exactly once |
| Stratified $K$-fold | each fold keeps class proportions; use for classification, especially imbalanced |
| LOOCV | $K=n$; $n$ fits; low bias, high variance, expensive |
| Bootstrap | resample **with** replacement |
| Repeated / shuffled | `KFold(shuffle=True, random_state=...)` — shuffle needed if data ordered |

**Choice of $K$:** small $K$ → each model trains on less data → pessimistic (higher bias) estimate, lower variance across folds' overlap; large $K$/LOOCV → low bias, higher variance (training sets nearly identical → highly correlated fold scores), higher compute. $K\in\{5,10\}$ is a compromise.

### A2.5 Tuning with CV
- `GridSearchCV(estimator=pipeline, param_grid={"selector__k":[5,10], "knn_regressor__n_neighbors":[1,5,20]}, scoring="r2", cv=inner_cv)`. Pipeline-in-grid ⇒ imputer/scaler/selector refit inside **every** fold. Naming: `<step name>__<param>`; a typo is an error (or a silently untuned parameter if misrouted).
- `refit=True` (default) refits the best config on the whole training set → `best_estimator_`, `best_params_`, `best_score_` (mean CV score, optimistic as an error estimate).
- Pre-fit manual alternative: split training into fitting/tuning; selected $k$ varies with the split → motivates CV.
- `clone(estimator).set_params(**{...})` for manual loops.

### A2.6 Two valid evaluation designs
| Design | Procedure | Use |
|---|---|---|
| A | train/report split; CV **inside training** for model selection; refit; evaluate **once** on reporting | a dedicated reporting set exists (Kaggle-style) |
| B | **Nested CV**: inner CV selects; outer CV estimates performance of the whole selection procedure | little data; want resampling estimate of the whole procedure |

Nested CV in sklearn: `cross_validate(GridSearchCV(pipe, grid, cv=inner), X, y, cv=outer, scoring=..., return_estimator=True)`. Selected hyper-parameters may differ across outer folds — acceptable: **the pipeline design is being evaluated, not one configuration.**

L02 §11.1 answers: **A ✔, B ✘** (selecting on the reporting set), **C ✔, D ✘** (CV score of the selected hyper-parameters is optimistically biased because selection used those folds).

CV inside GridSearch alone is **not** nested CV.

---

## A3. Regularized regression, SGD, PyTorch basics (L03, L04)

### A3.1 PyTorch essentials (L03)
- Tensor creation: `torch.tensor(list)`, `torch.from_numpy(arr)` (shares memory), `zeros/ones/rand/randn`, `*_like`, `torch.randint`, `torch.manual_seed`.
- `rand_like` on an int tensor fails (floats only) unless `dtype=torch.float`.
- Attributes: `.shape`, `.dtype`, `.device`, `.dim()`, `.numel()` (number of elements; `.size()` is the shape).
- `flatten`, `reshape`, `squeeze`; `cat` (existing dim) vs `stack` (new dim); `*`/`.mul` elementwise, `@`/`matmul` algebraic; methods ending `_` are in place (`add_`, `t_`, `zero_`, `pow_`).
- `.numpy()` and `from_numpy` **share memory**: modifying one changes the other.
- Incompatible `matmul` shapes raise `RuntimeError`.

### A3.2 Linear model and regularization
$$y_i=b+\sum_j x_{ij}w_j+\epsilon_i,\qquad J(b,w)=\sum_i\Big(y_i-b-\sum_j x_{ij}w_j\Big)^2$$
$$J\to J+\lambda R(w):\quad \text{Ridge } R=\sum w_j^2\ (\text{L2}),\quad \text{Lasso } R=\sum|w_j|\ (\text{L1}),\quad \text{ElasticNet } R=\lambda_{mix}\sum|w_j|+(1-\lambda_{mix})\sum w_j^2$$
- Purpose: reduce overfitting, handle collinearity and $p\gg n$. Constrained-optimization view.
- Ridge shrinks smoothly (no exact zeros); **Lasso sets coefficients exactly to 0** (selection); ElasticNet between.
- $\lambda$ via CV (`RidgeCV`, `LassoCV`, `ElasticNetCV`); `alpha` in sklearn = $\lambda$.
- **Scale features before penalized regression** (penalty depends on coefficient magnitude, which depends on units).
- OLS closed form: $\hat\beta=(X^TX)^{-1}X^Ty$ (with intercept column). Ridge: $\hat w=(X^TX+\lambda I)^{-1}X^Ty$.

### A3.3 SGD
$$\theta\leftarrow\theta-\gamma\,\frac{\partial J}{\partial\theta}$$
- $\gamma$ = learning rate. **Stochastic** = one random observation per update (per-sample); mini-batch = several; batch = all.
- Per-sample squared error: $\epsilon=y-\hat y$; $\partial J/\partial b=-2\epsilon$, $\partial J/\partial w=-2\epsilon x$.
- Ridge term per sample: $\frac{\alpha}{N}\|w\|^2$ (division by $N$ matches `SGDRegressor`'s scaling: `SGDRegressor(alpha=1/N, penalty="l2", l1_ratio=0, learning_rate="constant", eta0=lr)`).
- Each epoch: reshuffle with `torch.randperm`.
- SGD result ≈ OLS/Ridge closed form (L04 confirms coefficients close).

### A3.4 Autograd
| Item | Role |
|---|---|
| `requires_grad=True` | track operations to build the graph |
| `cost.backward()` | compute $\partial\text{cost}/\partial\theta$ for all tracked leaf tensors; call on a **scalar** |
| `.grad` | stores gradient; **accumulates** across backward calls |
| `.grad.zero_()` | reset to avoid accumulation |
| `torch.no_grad()` | disable tracking while updating parameters (otherwise in-place update on a leaf requiring grad errors / enters the graph) |
| `.detach()` | tensor without graph; required before `.numpy()` on a tensor with `requires_grad=True` |

Neural nets use exactly these five elements.

> **Exam hooks (A1–A3):** identify leakage in snippets; explain fixed vs fitted; nested vs plain CV; choice of $K$; why median imputation inside the pipeline; filter/wrapper/embedded matching; why scaling for lasso/SVM/kNN but not trees; what `zero_grad`/`no_grad`/`detach` do; why Lasso gives zeros and Ridge does not; why divide the penalty by $N$ in per-sample SGD.

---

## A4. Dimensionality reduction (L05-PCA, Lab 1, Lab 3, Lab 6, L07)

### A4.1 PCA
- Goal: orthogonal directions of maximal variance. Unsupervised (ignores $y$).
- Steps: center (and scale if features have different units) → covariance $S=\frac1{n-1}X^TX$ → eigendecomposition $S=V\Lambda V^T$ → scores $Z=XV_k$.
- Equivalent: SVD $X=U\Sigma V^T$; $\lambda_j=\sigma_j^2/(n-1)$.
- Explained variance ratio $=\lambda_j/\sum_i\lambda_i$. Choose $k$ by scree plot elbow, cumulative variance threshold (e.g. 90 %), or CV of a downstream model.
- Components are orthogonal; sign is arbitrary.
- Inside a `Pipeline`: `scaler → PCA(n_components=k) → model`; fit on train only (PCA is a fitted transform).
- Covariance PCA (unscaled) vs correlation PCA (standardized): see A1.5.
- Limits: linear only; variance ≠ relevance to $y$.

### A4.2 PCR vs PLS (Lab 1)
| Aspect | PCR | PLS |
|---|---|---|
| Directions chosen by | variance of $X$ only | covariance of $X$ with $y$ |
| Supervised | no | yes |
| Pipeline | `PCA` → `LinearRegression` | `PLSRegression(n_components=k)` |
- With few components PLS usually predicts better; both converge to OLS as $k\to p$.
- Choose $k$ by CV.

### A4.3 LDA vs PCA
- LDA (supervised): maximizes between-class / within-class scatter; at most $C-1$ discriminants. PCA ignores labels, so class-separating directions may be low-variance and discarded.

### A4.4 Kernel PCA (L07)
- PCA on feature-space images $\phi(x)$ via the centered kernel matrix $K_{ij}=\kappa(x_i,x_j)$.
- Handles nonlinear structure (concentric circles separable after RBF Kernel PCA). `KernelPCA(kernel="rbf", gamma=...)`.
- Hyper-parameters: kernel, $\gamma$. No explicit loadings.

### A4.5 MDS
- Embeds points so pairwise distances are preserved; classical MDS with Euclidean distance ≡ PCA.

### A4.6 t-SNE (Lab 3)
- Converts distances to neighbour probabilities (Gaussian in high-dim, Student-$t$ in low-dim); minimizes KL divergence between them.
- **Perplexity** ≈ effective number of neighbours (typical 5–50). Small → fragmented local clusters; large → more global structure.
- Preserves local structure; **global distances, cluster sizes and inter-cluster gaps are not interpretable**. Non-convex objective → results vary with seed. No `transform` for new points (fit on all; visualization only). Not for use as a model feature inside CV.

### A4.7 UMAP (Lab 3)
- Graph-based manifold approximation. `n_neighbors` (local vs global emphasis), `min_dist` (tightness of points in embedding). Faster than t-SNE, has `transform`, preserves more global structure (though still not metric-faithful).

### A4.8 Autoencoder (Lab 6)
- Encoder $f:\mathbb R^p\to\mathbb R^k$, decoder $g:\mathbb R^k\to\mathbb R^p$; minimize reconstruction loss $\|x-g(f(x))\|^2$ (MSE). Bottleneck $k<p$ forces compression.
- Linear AE with MSE spans the same subspace as PCA; nonlinear activations give nonlinear manifolds.
- Output layer: linear (or Sigmoid if inputs in $[0,1]$). Train on train only; evaluate reconstruction error on holdout.

> **Exam hooks:** why scale before PCA; PCR vs PLS; interpret scree plot; why not interpret t-SNE distances; effect of perplexity; PCA fit inside CV folds; AE vs PCA.

---

## A5. Support vector machines and kernels (L05-SVM, L06, L07, Lab 2)

### A5.1 Linear classifier
- Labels $y_i\in\{-1,+1\}$. Score $D_i=w^Tx_i+b$; prediction $=\mathrm{sign}(D_i)$.
- Hyperplane $w^Tx+b=0$; signed distance $D/\|w\|$. Correct classification $\iff y_iD_i>0$.
- **Perceptron:** for each $i$, if $y_iD_i\le0$: $w\leftarrow w+\eta y_ix_i$, $b\leftarrow b+\eta y_i$. Converges iff linearly separable; solution not unique, no margin notion.

### A5.2 Hard-margin SVM
- Margin boundaries $w^Tx+b=\pm1$; margin width $=2/\|w\|$.
$$\min_{w,b}\ \tfrac12\|w\|^2\quad\text{s.t.}\quad y_i(w^Tx_i+b)\ge1\ \forall i$$
- Only **support vectors** (points on the margin) determine the solution.

### A5.3 Soft margin and hinge loss
$$\min_{w,b,\xi}\ \tfrac12\|w\|^2+C\sum_i\xi_i\quad\text{s.t.}\ y_i(w^Tx_i+b)\ge1-\xi_i,\ \xi_i\ge0$$
Equivalent unconstrained form: $\ \min\ \tfrac12\|w\|^2+C\sum_i\max(0,\,1-y_iD_i)$ (**hinge loss**).
- Large $C$: penalize violations strongly → narrow margin, low bias / high variance (overfit risk). Small $C$: wide margin, more regularization. (sklearn `C` multiplies the loss; PyTorch version in Part C uses $\frac{1}{2C n}\|w\|^2$ + mean hinge — an equivalent rescaling.)
- Hinge loss is zero when $y_iD_i\ge1$ (correct with margin); linear penalty otherwise.
- `LinearSVC(C=...)` (squared hinge by default), `SVC(kernel="linear", C=...)`.
- Scale features first.

### A5.4 Dual form and the kernel trick
- Dual: $\max_\alpha\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,x_i^Tx_j$, $0\le\alpha_i\le C$, $\sum\alpha_iy_i=0$. Data enter only via inner products.
- Replace $x_i^Tx_j$ by $\kappa(x_i,x_j)=\phi(x_i)^T\phi(x_j)$ → nonlinear boundary in input space without computing $\phi$.
- Decision function: $f(x)=\sum_i\alpha_iy_i\kappa(x_i,x)+b$ (nonzero $\alpha_i$ ⇔ support vectors).

| Kernel | $\kappa(x,z)$ | Notes |
|---|---|---|
| Linear | $x^Tz$ | |
| Polynomial | $(\gamma x^Tz+r)^d$ | `degree`, `coef0` |
| RBF (Gaussian) | $\exp(-\gamma\|x-z\|^2)$ | large $\gamma$ → wiggly/overfit; small $\gamma$ → near-linear |
| Sigmoid | $\tanh(\gamma x^Tz+r)$ | not always PSD |
- Valid kernel ⇔ Gram matrix symmetric positive semi-definite (Mercer).
- RBF `gamma="scale"` default $=1/(p\cdot\mathrm{Var}(X))$. Tune $(C,\gamma)$ jointly with grid/CV.

### A5.5 Kernel perceptron (L07)
- Maintain counts $\alpha_j$ (init 0). Score of point $i$: $\sum_j\alpha_jy_j\kappa(x_j,x_i)$. If $y_i\cdot\text{score}\le0$ (misclassified / tie): $\alpha_i\mathrel{+}=1$. Predict $\mathrm{sign}(\sum_j\alpha_jy_j\kappa(x_j,x))$.

### A5.6 Kernel ridge regression (L07)
$$\hat\alpha=(K+\lambda I)^{-1}y,\qquad \hat y(x)=\sum_i\hat\alpha_i\kappa(x_i,x)$$
- Ridge regression in feature space; dual solution via one linear solve ($O(n^3)$). Contrast with SVR: KRR has dense $\alpha$; SVR sparse.

### A5.7 SVR (Lab 2)
- $\varepsilon$-insensitive loss: $\max(0,|y-\hat y|-\varepsilon)$. Points inside the $\varepsilon$-tube cost 0 and are not support vectors.
- Hyper-parameters: $C$ (penalty for outside-tube errors), $\varepsilon$ (tube width; larger → fewer support vectors, smoother), kernel/$\gamma$.
- Scale $X$ (and often $y$).

> **Exam hooks:** margin $=2/\|w\|$; effect of $C$ and $\gamma$; why support vectors only; kernel trick statement; when hinge loss is 0; why SVM needs scaling; perceptron vs SVM; KRR vs SVR.

---

## A6. Neural networks (L08, L09, L10, Labs 4–6)

### A6.1 MLP
- Layer: $h=\sigma(W x+b)$. Stack: input → hidden layers → output. Without nonlinearity the net collapses to a linear map.
- **Universal approximation:** one hidden layer with enough units and a non-polynomial activation approximates any continuous function on a compact set (existence, not trainability).
- Parameter count for layer $p_{in}\to p_{out}$: $p_{in}p_{out}+p_{out}$.

| Activation | Formula | Range | Note |
|---|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | (0,1) | vanishing gradient; binary output |
| Tanh | $\tanh z$ | (−1,1) | zero-centred |
| ReLU | $\max(0,z)$ | [0,∞) | default hidden; dead units for $z<0$ |
| Softmax | $e^{z_k}/\sum_je^{z_j}$ | simplex | multiclass output; `dim=1` over classes |

### A6.2 Output layer / loss pairing
| Task | Output units | Output activation | Loss | PyTorch |
|---|---|---|---|---|
| Regression | 1 (or $d$) | none (linear) | MSE | `nn.MSELoss` |
| Binary classification | 1 | Sigmoid | BCE $-[y\log p+(1-y)\log(1-p)]$ | `nn.BCELoss` (targets float, shape matching `(n,1)`) |
| Multiclass ($K$) | $K$ | Softmax | CCE $-\sum_ky_k\log p_k$ (one-hot $y$) | custom `CategoricalCrossEntropy` / `nn.CrossEntropyLoss` (logits + class indices; applies softmax internally — do **not** add Softmax before it) |
- Predicted class: `torch.argmax(P, dim=1)`; binary: `(p>0.5)`.
- Targets for CCE: one-hot `F.one_hot(y, K).float()`.

### A6.3 Training
- **Backpropagation:** chain rule through the graph; `loss.backward()` fills `.grad` of every parameter; `optimizer.step()` applies the update.
- Loop (per mini-batch): `optimizer.zero_grad()` → `pred=model(xb)` → `loss=loss_fn(pred,yb)` → `loss.backward()` → `optimizer.step()`.
- Epoch = one pass over the data; iteration = one mini-batch.
- Optimizers: `SGD(lr, momentum, weight_decay)`, `Adam(lr, weight_decay)` (adaptive per-parameter rates, momentum).
- `TensorDataset(X,y)` + `DataLoader(ds, batch_size, shuffle=True)`. Shuffle train; not holdout.
- `model.train()` / `model.eval()` toggle **layer behaviour** (dropout, batch norm); `torch.no_grad()` separately disables gradient tracking. Evaluate with both.
- `nn.Module`: define layers in `__init__` (after `super().__init__()`), computation in `forward`; `nn.ModuleList`/`nn.Sequential` for variable depth. `model.parameters()`.
- Input scaling and target scaling (Lab 5: fit `StandardScaler` for $y$ on train only; invert for reporting).

### A6.4 Regularization of networks (L10, Lab 6)
| Method | Mechanism | Detail |
|---|---|---|
| Early stopping | stop when tuning-set loss stops improving | patience; keep best weights; the tuning set must be separate from the reporting set |
| Weight decay | L2 penalty via optimizer `weight_decay` | |
| Dropout | zero each unit with prob. $p$ during training; scale by $1/(1-p)$ | off in `eval()` |
| Batch norm | normalize layer inputs per mini-batch: $\hat z=(z-\mu_B)/\sqrt{\sigma_B^2+\epsilon}$, then $\gamma\hat z+\beta$ | uses running stats in `eval()`; `BatchNorm1d(num_features)` |
- Overfitting signature: training loss ↓, tuning loss ↑.
- Hyper-parameters: depth, width, lr, batch size, $p$, weight decay, patience, epochs.

> **Exam hooks:** pair output activation + loss; why ReLU/ nonlinearity; explain each line of a training loop; effect of omitting `zero_grad`; why `eval()`; what dropout does at test time; early-stopping needs a tuning set; softmax `dim`.

---

## A7. Tree-based and ensemble methods (L11, L12, Lab 7)

### A7.1 Decision tree
- Recursive binary splits; each split maximizes impurity decrease: classification Gini $1-\sum p_k^2$ or entropy $-\sum p_k\log p_k$; regression: MSE reduction. Leaf prediction: majority class / mean.
- Hyper-parameters: `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha` (pruning). Deep tree: low bias, high variance. No scaling needed; captures interactions; unstable.

### A7.2 Bagging
- Bootstrap sample $B$ times (with replacement; ≈63.2 % unique points per sample since $1-(1-1/n)^n\to1-e^{-1}$), fit a tree to each, **average** (regression) or **vote** (classification). Reduces variance, not bias.
- **OOB** (out-of-bag) points ≈36.8 % per tree → free validation estimate (`oob_score=True`).

### A7.3 Random forest
- Bagging + at each split consider only a random subset of features (`max_features`; $\sqrt p$ for classification, $p/3$ regression heuristic). Decorrelates trees → greater variance reduction. `n_estimators` larger never overfits much; `max_features` smaller → more decorrelation, higher individual bias.
- Feature importance: mean impurity decrease (biased toward high-cardinality/continuous features) or permutation importance.

### A7.4 Boosting
- Sequential: each learner focuses on prior errors; reduces bias; shallow trees (stumps).
- **AdaBoost** ($y\in\{-1,+1\}$): weights $w_i=1/n$; for $t$: fit weak learner with weights, $\epsilon_t=\sum_iw_i\mathbb 1[h_t(x_i)\ne y_i]$, $\alpha_t=\tfrac12\ln\frac{1-\epsilon_t}{\epsilon_t}$, $w_i\leftarrow w_i\exp(-\alpha_ty_ih_t(x_i))$, renormalize. Final $H(x)=\mathrm{sign}\sum_t\alpha_th_t(x)$. Learners better than chance ($\epsilon<0.5$) get $\alpha>0$.
- **Gradient boosting:** fit each new tree to the negative gradient (residuals for squared error) of the loss; $F_m=F_{m-1}+\nu\,h_m$; `learning_rate` $\nu$ trade-off with `n_estimators`; overfits with too many trees. `HistGradientBoosting*`: binned features, fast on large $n$, native missing-value handling.

| | Bagging/RF | Boosting |
|---|---|---|
| Training | parallel, independent | sequential, dependent |
| Reduces | variance | bias (and variance) |
| Base learner | deep trees | shallow trees |
| Overfit with more trees | barely | yes |

> **Exam hooks:** why RF decorrelates; OOB definition; AdaBoost weight update; variance vs bias reduction; learning-rate/trees trade-off.

---

## A8. Clustering (L13, L14, L15, Lab 8)

### A8.1 K-means
- Objective: $\min\sum_k\sum_{x\in C_k}\|x-\mu_k\|^2$ (within-cluster SS / inertia).
- Lloyd: init centroids → **assign** each point to the nearest centroid → **update** centroids to cluster means → repeat until assignments/centroids stop changing. Monotone decrease; converges to a **local** minimum → `n_init`, k-means++.
- Assumes spherical, similar-size clusters; needs $K$; scale-sensitive; sensitive to outliers.
- Choosing $K$: elbow (inertia vs $K$), silhouette.

### A8.2 Gaussian mixture / EM
- Model $p(x)=\sum_k\pi_k\mathcal N(x\mid\mu_k,\Sigma_k)$. Soft assignments.
- **E-step:** responsibilities $\gamma_{ik}=\dfrac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)}$.
- **M-step:** $N_k=\sum_i\gamma_{ik}$, $\pi_k=N_k/n$, $\mu_k=\frac1{N_k}\sum_i\gamma_{ik}x_i$, $\Sigma_k=\frac1{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^T$.
- Log-likelihood increases each iteration; local optimum. K-means = hard-assignment, equal spherical covariance limit. Model selection by BIC/AIC (`covariance_type`: full/tied/diag/spherical).

### A8.3 Hierarchical (agglomerative)
- Start with $n$ singletons; merge the closest pair repeatedly; dendrogram height = merge distance; cut at height or `fcluster(Z, t, criterion="distance"/"maxclust")`.

| Linkage | Distance between clusters | Behaviour |
|---|---|---|
| Single | min pairwise | chaining; elongated clusters |
| Complete | max pairwise | compact, similar diameter |
| Average | mean pairwise | compromise |
| Ward | minimal increase in within-cluster SS | compact, similar size; Euclidean only |
- `linkage(X, method=...)`, `dendrogram(Z)`, `AgglomerativeClustering(n_clusters, linkage)`. Deterministic; $O(n^2)$ memory.

### A8.4 DBSCAN
- Parameters `eps` (radius), `min_samples`. **Core** point: ≥ `min_samples` points (including itself) within `eps`. **Border**: within `eps` of a core but not core. **Noise** (label −1): neither. Clusters = connected core points + their borders.
- Finds arbitrary shapes, labels outliers, no $K$. Struggles with varying density; scale-sensitive; eps via $k$-distance plot.

### A8.5 Distance metrics (Lab 8)
- Euclidean (magnitude + shape), Manhattan, cosine, **correlation distance** $1-r$ (groups by profile *shape*, ignoring level/scale). Lab 8: correlation distance clusters genes with similar patterns regardless of amplitude; Euclidean groups by amplitude.

### A8.6 Cluster validation
| Type | Metric | Range / reading |
|---|---|---|
| Internal | Silhouette $s=\dfrac{b-a}{\max(a,b)}$ ($a$ mean intra-cluster dist., $b$ mean nearest-other-cluster dist.) | [−1,1], higher better |
| Internal | Calinski–Harabasz (between/within SS ratio) | higher better |
| Internal | Davies–Bouldin | lower better |
| External (labels known) | Adjusted Rand Index | 1 perfect, ≈0 random, may be <0 |
| External | Normalized Mutual Information | [0,1] |
| Stability | agreement (ARI) of clusterings across subsamples / bootstraps / split-half | high ⇒ reproducible structure |
- Internal metrics favour compact convex clusters (bias against DBSCAN shapes). A clustering can be stable but meaningless; validate with several criteria.

> **Exam hooks:** why k-means local optima; GMM vs k-means; single-linkage chaining; DBSCAN point types; scaling effect; silhouette formula; why external validation needs labels.

---

## A9. Practice theory questions (with answer keys)

1. **Explain data leakage with an example of preprocessing. How is it prevented?** — Information from holdout influences training-time decisions (scaler, imputer, selector, hyper-parameters). Example: `StandardScaler().fit_transform(X)` before the split. Prevent: split first; fit on training only; wrap in `Pipeline`; CV with pipeline inside folds.
2. **Fixed vs fitted transforms; give two of each.** — Fixed: `log1p`, polynomial expansion. Fitted: `StandardScaler`, `SelectKBest`.
3. **Difference between parameters and hyper-parameters; how are hyper-parameters selected without touching the test set?** — A2.1, A2.5; CV on training data or a tuning split.
4. **Compare $K$-fold, LOOCV, and nested CV.** — A2.4, A2.6.
5. **Why does Lasso produce sparse solutions but Ridge does not?** — L1 constraint region has corners on the axes (the loss contour touches at a corner → coefficient exactly 0); L2 ball is smooth, shrinks without zeroing.
6. **Derive the SGD update for squared error with one feature.** — $\hat y=b+wx$, $L=(y-\hat y)^2$; $\partial L/\partial w=-2(y-\hat y)x$, $\partial L/\partial b=-2(y-\hat y)$; $w\leftarrow w+2\gamma(y-\hat y)x$, $b\leftarrow b+2\gamma(y-\hat y)$.
7. **Why standardize before PCA? What changes if you don't?** — A4.1/A1.5.
8. **PCR vs PLS.** — A4.2.
9. **Why can't t-SNE inter-cluster distances be interpreted? Role of perplexity?** — A4.6.
10. **State the soft-margin SVM objective; effect of $C$.** — A5.3.
11. **What is the kernel trick? Why does it avoid computing $\phi$?** — A5.4: only inner products appear; replaced by $\kappa$.
12. **Effect of RBF $\gamma$.** — large: each point's influence local, complex boundary, overfit; small: smooth, underfit.
13. **Choose output activation and loss for (a) house price, (b) spam/not spam, (c) 10-digit recognition.** — (a) linear+MSE; (b) sigmoid+BCE; (c) softmax+CCE.
14. **Why is a nonlinearity needed between layers?** — Composition of linear maps is linear.
15. **What does `optimizer.zero_grad()` do and what happens without it?** — Clears accumulated `.grad`; without it gradients sum across batches → wrong updates.
16. **Dropout at train vs test.** — Random zeroing (scale $1/(1-p)$) in `train()`; identity in `eval()`.
17. **Why does bagging reduce variance? Why does RF decorrelate further?** — Averaging $B$ i.i.d.-like models with variance $\sigma^2$ gives $\sigma^2/B$; correlation $\rho$ leaves $\rho\sigma^2$ floor; random feature subsets reduce $\rho$.
18. **Boosting vs bagging.** — A7.4 table.
19. **Describe the k-means algorithm; why can it give different answers?** — A8.1.
20. **Differentiate DBSCAN core/border/noise; when prefer over k-means?** — A8.4.
21. **How would you check whether a clustering is reliable?** — A8.6: stability across bootstrap/subsamples, ARI, silhouette.
22. **Describe nested CV for evaluating a pipeline with SelectKBest and k-NN.** — Outer split $K_o$ folds; inside each outer training portion run `GridSearchCV` over `selector__k`, `knn__n_neighbors`; refit best; score on outer fold; report mean±SD across outer folds.

---

## A10. Hyper-parameter glossary

| Hyper-parameter | Model | Larger value → |
|---|---|---|
| $k$ (`n_neighbors`) | kNN | smoother, higher bias |
| `k` | SelectKBest | more features kept |
| $\lambda$/`alpha` | Ridge/Lasso | more shrinkage |
| `l1_ratio` | ElasticNet | more L1 |
| `eta0`/`lr` | SGD | bigger steps (may diverge) |
| `n_components` | PCA/PLS | more variance/information retained |
| `perplexity` | t-SNE | more global structure |
| `n_neighbors`,`min_dist` | UMAP | more global; looser points |
| `C` | SVM/SVR | less regularization |
| `gamma` | RBF | more local, overfit |
| `epsilon` | SVR | wider tube, sparser |
| `degree` | poly kernel | more flexible |
| `hidden units / layers` | MLP | more capacity |
| `dropout p` | NN | more regularization |
| `weight_decay` | NN | more L2 |
| `patience` | early stopping | later stop |
| `max_depth` | tree | more variance |
| `n_estimators` | RF/boosting | RF: stable; boosting: may overfit |
| `max_features` | RF | less decorrelation |
| `learning_rate` | boosting | faster fitting, higher overfit risk |
| `n_clusters` | k-means/Agglo/GMM | finer partition |
| `eps`, `min_samples` | DBSCAN | larger eps → merges; larger min_samples → more noise |

## A11. Formula sheet

$$\text{Standardize: } z=\tfrac{x-\mu}{\sigma}\qquad \text{Ridge: } \hat w=(X^TX+\lambda I)^{-1}X^Ty$$
$$\text{SGD: } \theta\leftarrow\theta-\gamma\nabla_\theta J\qquad \text{Sigmoid: } \sigma(z)=\tfrac1{1+e^{-z}}$$
$$\text{Softmax: } p_k=\tfrac{e^{z_k}}{\sum_je^{z_j}}\qquad \text{BCE: } -\tfrac1n\sum[y\log p+(1-y)\log(1-p)]$$
$$\text{CCE: } -\tfrac1n\sum_i\sum_ky_{ik}\log p_{ik}\qquad \text{Hinge: } \max(0,1-yD)$$
$$\text{Margin: } \tfrac2{\|w\|}\qquad \text{RBF: } e^{-\gamma\|x-z\|^2}\qquad \text{KRR: } \alpha=(K+\lambda I)^{-1}y$$
$$\text{AdaBoost: } \alpha=\tfrac12\ln\tfrac{1-\epsilon}\epsilon,\ w\leftarrow w\,e^{-\alpha yh}$$
$$\text{Silhouette: } \tfrac{b-a}{\max(a,b)}\qquad \text{Gini: } 1-\sum p_k^2$$

---

# PART B — CODE UNDERSTANDING (Q3, Q4)

## B1. Reading checklist (apply to any given snippet)

1. **Inputs/outputs:** shapes and dtypes of every tensor/array; label convention ($\{-1,+1\}$, $\{0,1\}$, one-hot, integer).
2. **Data flow:** what is fitted, on which data (train vs holdout); any leakage.
3. **Loop structure:** epochs → mini-batches/samples → forward → loss → backward → update.
4. **Gradient bookkeeping:** `requires_grad`, `backward()`, `no_grad()`, `zero_grad()` / `.grad.zero_()`.
5. **Mode:** `train()` vs `eval()`; shuffling; dropout/BN active?
6. **Hyper-parameters:** which exist, what each controls, which are tuned.
7. **Output:** what is returned/printed; what metric; what a "good" value looks like.
8. **Edge cases:** ties (`sign(0)=0`), empty clusters, division by zero, `log(0)`.

Answer format for "explain this code": (i) one-sentence purpose; (ii) block-by-block explanation; (iii) line-level notes on non-obvious lines (shape, in-place op, indexing); (iv) complexity/limits or errors.

## B2. Common PyTorch/sklearn pitfalls (frequent trace/bug questions)

| Symptom / pattern | Explanation | Fix |
|---|---|---|
| Missing `optimizer.zero_grad()` | gradients accumulate across iterations | call before `backward()` |
| Parameter update outside `torch.no_grad()` | in-place op on a leaf requiring grad → error / update recorded in graph | wrap update in `with torch.no_grad():` |
| `w.grad` not zeroed in manual SGD | accumulation | `w.grad.zero_()` after update |
| Missing `model.eval()` at evaluation | dropout active; BN uses batch stats | `model.eval()` + `torch.no_grad()` |
| `eval()` assumed to stop gradients | it does not | add `torch.no_grad()` |
| `nn.Softmax(dim=0)` on `(n,K)` | normalizes across samples | `dim=1` |
| Softmax before `nn.CrossEntropyLoss` | double softmax | feed logits |
| Targets `(n,)` vs predictions `(n,1)` | broadcasting makes `(n,n)` loss silently | `y.reshape(-1,1)` |
| `BCELoss` with long targets | dtype error | `.float()` |
| `torch.sign(0)=0` | zero score is neither class | tie rule from question (`<=0` counts as error in perceptron) |
| `fit_transform` on holdout | refits scaler on holdout (leak/inconsistent) | `transform` only |
| `y_i * score <= 0` vs `< 0` | boundary points updated or not | use `<= 0` for perceptron |
| `.numpy()` on tensor requiring grad | error | `.detach().numpy()` |
| `shuffle=True` on evaluation loader | harmless but pointless; on train needed | shuffle train only |
| `GridSearchCV` param name `k` instead of `selector__k` | error / not routed | `<step>__<param>` |
| Cluster centroid of empty cluster | NaN mean | keep old centroid / reinit |
| Different `random_state` → different result | stochastic init/split | fix seeds for comparison |

## B3. Annotated walkthroughs

### B3.1 Perceptron training loop
```python
for epoch in range(self.n_epochs):                       # passes over the data
    for x_i, y_i in zip(X, y):                           # one sample at a time (online)
        score = y_i * (x_i @ self.w + self.b)            # y*D: >0 correct side, <=0 wrong/on boundary
        if score <= 0:
            self.w = self.w + self.lr * y_i * x_i        # rotate boundary toward x_i's side
            self.b = self.b + self.lr * y_i
```
- `x_i @ w` scalar dot product; `y_i*(…)` positive iff sign agrees with label ($y\in\{-1,+1\}$).
- Update only on mistakes; correct points leave $w$ unchanged. Terminates early iff data linearly separable (no convergence guarantee otherwise → fixed `n_epochs`).
- If labels were $\{0,1\}$ the product logic is wrong (0 label never updates properly).

### B3.2 SGD linear regression with autograd
```python
self.w = torch.zeros(d, requires_grad=True)       # leaf tensors tracked by autograd
for i in torch.randperm(n):                        # new random order each epoch
    y_pred = X[i] @ self.w + self.b                # forward
    cost = (y[i] - y_pred)**2 + self.alpha/n * self.w.pow(2).sum()   # squared error + L2
    cost.backward()                                # fills w.grad, b.grad
    with torch.no_grad():                          # updates must not be tracked
        self.w -= self.lr * self.w.grad            # in-place step: w <- w - lr * grad
        self.w.grad.zero_()                        # clear, else gradients sum
```
- Swapping `.pow(2).sum()` for `.abs().sum()` gives L1; its subgradient is `torch.sign(w)` (0 at 0).
- `cost` is a scalar (shape `(1,)` here) — `backward()` requires scalar.
- Without `no_grad`: RuntimeError "a leaf Variable that requires grad is being used in an in-place operation".

### B3.3 Manual MLP (parameters as tensors)
- Parameters `W1 (d,h)`, `b1 (h)`, `W2 (h,1)`, `b2 (1)` created with `requires_grad_()`. Forward: `H=relu(X@W1+b1)`; `out=sigmoid(H@W2+b2)`; loss BCE.
- Loop identical to B3.2; list `params` lets one `for` update all.
- `X[i:i+1]` (slice) keeps a 2-D `(1,d)` shape so `@` with `(d,h)` works; `X[i]` would be 1-D and give 1-D hidden, still valid but `H@W2` shape differs.

### B3.4 `nn.Module` classifier + training loop
```python
class MLP(nn.Module):
    def __init__(self, ...):
        super().__init__()                    # registers sub-modules/parameters
        self.layers = nn.ModuleList(layers)   # ModuleList (not list) so parameters() sees them
    def forward(self, X):
        for layer in self.layers: X = layer(X)
        return X
```
```python
for epoch in range(n_epochs):
    model.train()                             # dropout on, BN uses batch stats
    for Xb, yb in loader:                     # mini-batches from DataLoader
        optimizer.zero_grad()                 # clear previous grads
        cost = criterion(model(Xb), yb)       # forward + loss
        cost.backward()                       # backprop
        optimizer.step()                      # parameter update
```
- A plain Python `list` of layers would hide parameters from `model.parameters()` → optimizer updates nothing.
- Evaluation: `model.eval()` + `with torch.no_grad():` + `argmax(dim=1)` (multiclass) or `>0.5` (binary).

### B3.5 Early stopping
- After each epoch: compute loss on tuning set (`eval()`, `no_grad`); if improved by > `min_delta` → store `state_dict` copy, reset counter; else counter+1; stop when counter ≥ `patience`; then `load_state_dict(best_state)`.
- `{k: v.clone() ...}` is required: `state_dict()` returns references that continue to change as training goes on.
- Tuning loss must **not** be the reporting set.

### B3.6 Dropout / BatchNorm placement
`Linear → BatchNorm1d(h) → ReLU → Dropout(p) → Linear`. `BatchNorm1d` needs `h` = number of features of the preceding layer; requires batch size >1 in `train()` mode.

### B3.7 `CategoricalCrossEntropy`
```python
class CategoricalCrossEntropy(nn.Module):
    def forward(self, y_pred, y_true):          # y_pred: softmax probs (n,K); y_true: one-hot (n,K)
        cost = 0
        for ii in range(y_true.shape[1]):       # loop over classes
            cost -= y_true[:, ii] * torch.log(y_pred[:, ii])   # only true class contributes
        return cost.mean(0)                      # average over samples
```
- Equals `nn.CrossEntropyLoss` applied to logits (verified numerically in Part C). `log(0)` → `-inf`; clamp for safety.

### B3.8 AdaBoost loop
- `eps` = weighted error; `alpha=0.5*log((1-eps)/eps)`; `w *= exp(-alpha*y*pred)` raises weight of mistakes ($y\cdot pred=-1$) and lowers weight of correct ones; normalize; prediction `sign(Σ α h)`. `eps` clipped to avoid division by zero.

### B3.9 Bagging
- `resample(X, y, random_state=i)` = bootstrap with replacement; unpruned tree per bootstrap; predict by majority vote (`bincount.argmax` row-wise; needs non-negative integer labels).

### B3.10 K-means loop
- `cdist(X, centroids)` `(n,k)`; `argmin(dim=1)` assignment; mean of members update; stop on `allclose`. Empty-cluster guard retains previous centroid.

### B3.11 Kernel perceptron
- `K` precomputed `(n,n)`; `score = sum(alpha*y*K[:,j])` is the decision value at $x_j$; update counts `alpha[j]+=1` on error; `predict` uses only points with $\alpha>0$ (support set) → `K(X_new, X_sv) @ (alpha*y_sv)`.

### B3.12 Pipeline + GridSearchCV
```python
pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                 ("selector", SelectKBest(f_regression)),
                 ("knn", KNeighborsRegressor())])
grid = GridSearchCV(pipe, {"selector__k":[5,10], "knn__n_neighbors":[1,5,20]}, cv=5, scoring="r2")
grid.fit(X_train, y_train)          # for each of 6 configs × 5 folds: refit ALL steps on fitting folds
grid.best_params_; grid.best_estimator_ ; grid.score(X_report, y_report)
```
- Number of fits $=|\text{grid}|\times K+1$ (refit) $=6\cdot5+1=31$.
- `selector__k` goes to step `selector`'s `k`.

### B3.13 Nested CV
```python
inner = KFold(5, shuffle=True, random_state=0); outer = KFold(5, shuffle=True, random_state=1)
search = GridSearchCV(pipe, grid, cv=inner, scoring="r2")
res = cross_validate(search, X, y, cv=outer, scoring="r2", return_estimator=True)
res["test_score"]          # per-outer-fold performance of the *whole procedure*
[e.best_params_ for e in res["estimator"]]
```
- Fits: $5\times(|\text{grid}|\cdot5+1)$.

### B3.14 Cluster stability by subsampling
- Repeatedly: subsample 80 %, cluster, predict/label shared points, compare with reference via ARI; mean ARI ≈ 1 ⇒ stable. Bootstrap: resample with replacement; split-half: cluster each half and compare via a classifier trained on one half.

### B3.15 sklearn dimension-reduction snippets
```python
PCA(n_components=2).fit(X_train).transform(X_test)   # fitted on train
PLSRegression(n_components=3).fit(X_train, y_train).predict(X_test)
TSNE(perplexity=30, random_state=0).fit_transform(X)  # no .transform for new data
umap.UMAP(n_neighbors=15, min_dist=0.1).fit_transform(X)
```

## B4. Worked practice questions (Q3/Q4 style)

**Q-B1.** Identify the bug and fix.
```python
for epoch in range(10):
    for xb, yb in loader:
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
```
*Answer:* no `optimizer.zero_grad()` → gradients accumulate; add before `backward()` (or at top of loop body).

**Q-B2.** What does this print?
```python
w = torch.tensor([1., 2.], requires_grad=True)
(w**2).sum().backward(); (w**2).sum().backward()
print(w.grad)
```
*Answer:* first backward gives $2w=[2,4]$; second accumulates → `tensor([4., 8.])`.

**Q-B3.** Explain `torch.argmax(P, dim=1)` with `P` shape `(n,3)`. *Answer:* index of the max probability across the 3 columns for each row → `(n,)` integer class predictions.

**Q-B4.** Why is `X_scaled = StandardScaler().fit_transform(X)` followed by `cross_val_score(model, X_scaled, y)` leaky? *Answer:* scaler statistics use every fold's validation rows; fix by putting scaler in a `Pipeline` passed to `cross_val_score`.

**Q-B5.** Given `SVC(kernel="rbf", C=1000, gamma=100)` achieving 100 % train, 60 % test accuracy — diagnose. *Answer:* overfitting (large $C$, large $\gamma$); lower both, tune by CV.

**Q-B6.** Training loss falls, validation loss rises after epoch 20. *Answer:* overfitting; use early stopping (best epoch ≈ 20), dropout, weight decay, smaller network.

**Q-B7.** Explain what `nn.Dropout(0.5)` does in `train()` vs `eval()`. *Answer:* A6.4.

**Q-B8.** `net = MLP(...); optim.Adam(net.parameters())` with layers stored in a plain list → no learning. *Answer:* parameters not registered; use `nn.ModuleList`.

**Q-B9.** In the perceptron, what changes if the check is `score < 0`? *Answer:* a point exactly on the boundary (score 0, e.g. at initialization with $w=0$) never triggers an update → with $w=0,b=0$ all scores are 0 and the model never learns.

**Q-B10.** In k-means, what happens with two identical initial centroids? *Answer:* `argmin` assigns all of their points to the lower index; the other becomes empty → NaN mean unless guarded.

---

## Appendix B — Bugs and errors found in the repo (Q3/Q4 bug-spotting practice)

| # | Location | Defect | Correct |
|---|---|---|---|
| 1 | L01 §5 "correct" leakage demo | classifier fit on `X_train_c` (all 5000 raw columns) instead of selected features; selected arrays unused | `selector.fit_transform(X_train, y_train)`; `selector.transform(X_holdout)`; fit/score the model on the selected arrays |
| 2 | L01 commented `ColumnTransformer` cell | transformers listed without tuple parentheses | `[("name", transformer, cols), ...]` |
| 3 | `coding_test_DS4021.ipynb` | stored attempt contains errors in pipeline/class syntax (see notebook) — re-derive: preprocess inside `Pipeline`, fit on train only, tune $k$ on tuning data, score once on holdout | — |
| 4 | Recurrent pattern | `fit_transform` on holdout / full data before split | `fit` on train, `transform` on both |
| 5 | Recurrent pattern | `y` shape `(n,)` vs predictions `(n,1)` | reshape |

Notes: Appendix entries 3 and 5 are summaries from the earlier review; verify against the notebook before relying on specifics.

---

# PART C — CODE IMPLEMENTATION (Q5)

## C0. Conventions and template

- **Read the question's definitions first**: label set ($\{-1,+1\}$ vs $\{0,1\}$ vs one-hot), tie/zero rule, loss normalization, update rule. The syntax sheet states: "Use the question's definitions, label convention, formulas, and requested algorithm."
- Skeleton for a trainable model:
  1. `__init__`: store hyper-parameters only.
  2. `fit(X, y)`: initialize parameters (zeros / small random), loop epochs → samples/batches → forward → loss → gradient → update; `return self`.
  3. `predict(X)`: deterministic forward pass; use `torch.sign` / `argmax(dim=1)` / threshold.
- Readability: descriptive names, one-line comments for each non-obvious step, shapes in comments, no dead code.
- Style tips: `torch.randperm(n)` per epoch for SGD; `torch.no_grad()` around manual updates; `.reshape(-1,1)` for regression targets with `nn` models; `clamp` for `log` and hinge; `torch.cdist` for pairwise distances.
- Variants to practice: L1 penalty (`torch.sign(w)` subgradient or `w.abs().sum()`); ridge with $\alpha/n$; perceptron with different tie rule (`<` vs `<=`); hinge with `C`; RBF vs polynomial kernel $(x^Tz+1)^d$; softmax vs sigmoid output.
- Index of implementations (all executed and checked; accuracy/metric printed by the demo lines):

| ID | Algorithm | ID | Algorithm |
|---|---|---|---|
| C1 | Perceptron | C11 | K-means |
| C2/C2b | Linear regression SGD (manual / autograd, L1/L2) | C12 | AdaBoost |
| C3 | Logistic regression (BCE) | C13 | Bagging |
| C4 | CCE loss, softmax regression | C14 | Gradient boosting (regression) |
| C5 | Linear SVM (hinge; autograd / manual) | C15 | K-fold CV from scratch |
| C6 | Kernel perceptron | C16 | StandardScaler, PCA |
| C7 | Kernel ridge regression | C17 | Silhouette |
| C8 | MLP (`nn.Module`) binary / multiclass / regression | C18 | GMM-EM |
| C9 | Manual MLP | C19 | kNN |
| C10 | Early stopping | | |

Verified results (seeded demo): Perceptron train acc 1.0; kernel perceptron on moons ≈ 0.97+; k-means ARI 1.0; GMM ARI 1.0 (k-means init); logistic regression on moons ≈ 0.85 (linear boundary limit); AdaBoost > single stump; CCE equals `nn.CrossEntropyLoss`; manual BCE equals `nn.BCELoss`; PCA variance ratio equals sklearn; silhouette equals sklearn.

```python
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_blobs, make_moons, make_classification, make_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(0)
```

### C1. Perceptron
```python
class Perceptron:
    def __init__(self, lr=0.1, n_epochs=50):
        self.lr = lr
        self.n_epochs = n_epochs

    def fit(self, X, y):                       # y in {-1,+1}
        n, d = X.shape
        self.w = torch.zeros(d)
        self.b = torch.zeros(1)
        for epoch in range(self.n_epochs):
            for x_i, y_i in zip(X, y):
                score = y_i * (x_i @ self.w + self.b)   # signed classification score D_i
                if score <= 0:                          # misclassified OR on the boundary
                    self.w = self.w + self.lr * y_i * x_i
                    self.b = self.b + self.lr * y_i
        return self

    def predict(self, X):
        return torch.sign(X @ self.w + self.b)


X, y = make_blobs(n_samples=100, centers=[[-2, -2], [2, 2]], cluster_std=0.7, random_state=1)
Xt = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(np.where(y == 1, 1, -1), dtype=torch.float32)
p = Perceptron().fit(Xt, yt)
print("Perceptron acc", (p.predict(Xt) == yt).float().mean().item())
```

### C2. Linear regression SGD (manual grad)
```python
class LinearRegressionSGD:
    def __init__(self, lr=0.01, n_epochs=100, alpha=0.0):
        self.lr, self.n_epochs, self.alpha = lr, n_epochs, alpha

    def fit(self, X, y):
        n, d = X.shape
        self.w = torch.zeros(d)
        self.b = torch.zeros(1)
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                x_i, y_i = X[i], y[i]
                err = y_i - (x_i @ self.w + self.b)
                grad_w = -2 * err * x_i + 2 * self.alpha / n * self.w   # ridge term
                grad_b = -2 * err
                self.w = self.w - self.lr * grad_w
                self.b = self.b - self.lr * grad_b
        return self

    def predict(self, X):
        return X @ self.w + self.b


Xr, yr = make_regression(n_samples=200, n_features=3, noise=5, random_state=0)
Xr = torch.tensor(StandardScaler().fit_transform(Xr), dtype=torch.float32)
yr = torch.tensor(yr, dtype=torch.float32)
yr = (yr - yr.mean()) / yr.std()
m = LinearRegressionSGD(lr=0.01, n_epochs=30).fit(Xr, yr)
mse = ((m.predict(Xr) - yr) ** 2).mean().item()
print("LinReg SGD mse", round(mse, 4))
# check against closed form
Xb = torch.cat([Xr, torch.ones(Xr.shape[0], 1)], dim=1)
beta = torch.linalg.solve(Xb.T @ Xb, Xb.T @ yr)
print("closed form mse", round(((Xb @ beta - yr) ** 2).mean().item(), 4))
```

### C2b. Autograd version, L1 via torch.sign
```python
class LinearRegressionAutograd:
    def __init__(self, lr=0.01, n_epochs=100, alpha=0.0, penalty="l2"):
        self.lr, self.n_epochs, self.alpha, self.penalty = lr, n_epochs, alpha, penalty

    def fit(self, X, y):
        n, d = X.shape
        self.w = torch.zeros(d, requires_grad=True)
        self.b = torch.zeros(1, requires_grad=True)
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                y_pred = X[i] @ self.w + self.b
                cost = (y[i] - y_pred) ** 2
                if self.penalty == "l2":
                    cost = cost + self.alpha / n * self.w.pow(2).sum()
                else:
                    cost = cost + self.alpha / n * self.w.abs().sum()
                cost.backward()
                with torch.no_grad():
                    self.w -= self.lr * self.w.grad
                    self.b -= self.lr * self.b.grad
                    self.w.grad.zero_()
                    self.b.grad.zero_()
        return self

    def predict(self, X):
        with torch.no_grad():
            return X @ self.w + self.b


for pen in ["l2", "l1"]:
    m2 = LinearRegressionAutograd(lr=0.01, n_epochs=20, alpha=5.0, penalty=pen).fit(Xr, yr)
    print(pen, "autograd mse", round(((m2.predict(Xr) - yr) ** 2).mean().item(), 4))

# L1 subgradient by hand: d|w|/dw = torch.sign(w)
w = torch.tensor([-2.0, 0.0, 3.0])
print("sign subgradient", torch.sign(w))
```

### C3. Logistic regression (BCE)
```python
def sigmoid(z):
    return 1 / (1 + torch.exp(-z))


class LogisticRegressionSGD:
    def __init__(self, lr=0.1, n_epochs=50):
        self.lr, self.n_epochs = lr, n_epochs

    def fit(self, X, y):                       # y in {0,1}
        n, d = X.shape
        self.w = torch.zeros(d)
        self.b = torch.zeros(1)
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                p = sigmoid(X[i] @ self.w + self.b)
                # dBCE/dz = p - y  ->  gradient is (p - y) * x
                self.w = self.w - self.lr * (p - y[i]) * X[i]
                self.b = self.b - self.lr * (p - y[i])
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).long()


Xm, ym = make_moons(300, noise=0.2, random_state=0)
Xm = torch.tensor(StandardScaler().fit_transform(Xm), dtype=torch.float32)
ym = torch.tensor(ym, dtype=torch.float32)
lr_m = LogisticRegressionSGD().fit(Xm, ym)
print("LogReg moons acc (linear boundary, expect ~0.85)", (lr_m.predict(Xm) == ym.long()).float().mean().item())


def bce(p, y, eps=1e-7):
    p = torch.clamp(p, eps, 1 - eps)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


# check manual BCE == nn.BCELoss
pp = torch.rand(10)
yy = (torch.rand(10) > 0.5).float()
print("bce match", torch.allclose(bce(pp, yy), nn.BCELoss()(pp, yy), atol=1e-5))
```

### C4. Softmax regression
```python
class CategoricalCrossEntropy(nn.Module):
    def forward(self, y_pred, y_true):
        cost = 0
        for ii in range(y_true.shape[1]):
            cost -= y_true[:, ii] * torch.log(y_pred[:, ii].clamp_min(1e-12))
        return cost.mean(0)


logits = torch.randn(6, 4)
probs = torch.softmax(logits, dim=1)
labels = torch.tensor([0, 3, 1, 2, 2, 0])
onehot = torch.nn.functional.one_hot(labels, 4).float()
print("CCE match", torch.allclose(CategoricalCrossEntropy()(probs, onehot),
                                  nn.CrossEntropyLoss()(logits, labels), atol=1e-5))


class SoftmaxRegression:
    def __init__(self, n_classes, lr=0.1, n_epochs=50):
        self.k, self.lr, self.n_epochs = n_classes, lr, n_epochs

    def fit(self, X, y):                       # y integer labels
        n, d = X.shape
        self.W = torch.zeros(d, self.k)
        self.b = torch.zeros(self.k)
        Y = torch.zeros(n, self.k)
        Y[torch.arange(n), y] = 1.0           # one-hot
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                p = torch.softmax(X[i] @ self.W + self.b, dim=0)   # (k,)
                g = p - Y[i]                                       # dCCE/dz
                self.W = self.W - self.lr * torch.outer(X[i], g)
                self.b = self.b - self.lr * g
        return self

    def predict(self, X):
        return torch.argmax(torch.softmax(X @ self.W + self.b, dim=1), dim=1)


Xc, yc = make_classification(500, n_features=2, n_informative=2, n_redundant=0, n_classes=3,
                             n_clusters_per_class=1, random_state=1234)
Xc = torch.tensor(StandardScaler().fit_transform(Xc), dtype=torch.float32)
yc = torch.tensor(yc)
sm = SoftmaxRegression(3).fit(Xc, yc)
print("Softmax reg acc", (sm.predict(Xc) == yc).float().mean().item())
```

### C5. Linear SVM (hinge)
```python
class LinearSVM:
    """J = (1/n) sum hinge + (1/(2*C*n)) ||w||^2  (per-sample SGD, autograd)."""
    def __init__(self, C=1.0, lr=0.01, n_epochs=100):
        self.C, self.lr, self.n_epochs = C, lr, n_epochs

    def fit(self, X, y):                       # y in {-1,+1}
        n, d = X.shape
        self.w = torch.zeros(d, requires_grad=True)
        self.b = torch.zeros(1, requires_grad=True)
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                z = X[i] @ self.w + self.b
                hinge = torch.clamp(1 - y[i] * z, min=0)
                cost = hinge + self.w.pow(2).sum() / (2 * self.C * n)
                cost.backward()
                with torch.no_grad():
                    self.w -= self.lr * self.w.grad
                    self.b -= self.lr * self.b.grad
                    self.w.grad.zero_()
                    self.b.grad.zero_()
        return self

    def decision_function(self, X):
        with torch.no_grad():
            return X @ self.w + self.b

    def predict(self, X):
        return torch.sign(self.decision_function(X))


Xs, ys = make_blobs(n_samples=100, centers=[[-1.5, -1.5], [1.5, 1.5]], cluster_std=1.0, random_state=3)
Xs = torch.tensor(StandardScaler().fit_transform(Xs), dtype=torch.float32)
ys = torch.tensor(np.where(ys == 1, 1.0, -1.0), dtype=torch.float32)
svm = LinearSVM(C=1.0).fit(Xs, ys)
print("LinearSVM acc", (svm.predict(Xs) == ys).float().mean().item())


# manual sub-gradient version (no autograd)
class LinearSVMManual:
    def __init__(self, C=1.0, lr=0.01, n_epochs=100):
        self.C, self.lr, self.n_epochs = C, lr, n_epochs

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b = torch.zeros(d), torch.zeros(1)
        for epoch in range(self.n_epochs):
            for i in torch.randperm(n):
                margin = y[i] * (X[i] @ self.w + self.b)
                grad_w = self.w / (self.C * n)          # gradient of regulariser
                grad_b = torch.zeros(1)
                if margin < 1:                          # inside margin / misclassified
                    grad_w = grad_w - y[i] * X[i]
                    grad_b = grad_b - y[i]
                self.w = self.w - self.lr * grad_w
                self.b = self.b - self.lr * grad_b
        return self

    def predict(self, X):
        return torch.sign(X @ self.w + self.b)


svm2 = LinearSVMManual().fit(Xs, ys)
print("LinearSVMManual acc", (svm2.predict(Xs) == ys).float().mean().item())
```

### C6. Kernel perceptron
```python
class KernelPerceptron:
    def __init__(self, gamma=1.0, n_epochs=10):
        self.gamma, self.n_epochs = gamma, n_epochs

    def kernel(self, A, B):                    # RBF kernel matrix, A (n,d), B (m,d) -> (n,m)
        sq = torch.cdist(A, B) ** 2
        return torch.exp(-self.gamma * sq)

    def fit(self, X, y):                       # y in {-1,+1}
        n = X.shape[0]
        K = self.kernel(X, X)                  # (n,n) precomputed
        alpha = torch.zeros(n)
        for epoch in range(self.n_epochs):
            for j in range(n):
                score = torch.sum(alpha * y * K[:, j])
                y_hat = torch.sign(score)
                if y_hat != y[j]:              # includes score == 0 (sign 0)
                    alpha[j] += 1
        keep = alpha > 0
        self.alpha, self.X_sv, self.y_sv = alpha[keep], X[keep], y[keep]
        return self

    def predict(self, X):
        K = self.kernel(X, self.X_sv)          # (m, n_sv)
        scores = K @ (self.alpha * self.y_sv)  # (m,)
        return torch.sign(scores)


Xk, yk = make_moons(200, noise=0.2, random_state=42)
Xk = torch.tensor(Xk, dtype=torch.float32)
yk = torch.tensor(np.where(yk == 1, 1.0, -1.0), dtype=torch.float32)
kp = KernelPerceptron(gamma=1.0, n_epochs=10).fit(Xk, yk)
print("KernelPerceptron acc", (kp.predict(Xk) == yk).float().mean().item(), "n_sv", len(kp.alpha))
```

### C7. Kernel ridge regression (closed form)
```python
class KernelRidge:
    def __init__(self, lam=1e-3, gamma=10.0):
        self.lam, self.gamma = lam, gamma

    def kernel(self, A, B):
        return torch.exp(-self.gamma * torch.cdist(A, B) ** 2)

    def fit(self, X, y):
        n = X.shape[0]
        K = self.kernel(X, X)
        self.alpha = torch.linalg.solve(self.lam * torch.eye(n) + K, y)   # (lam I + K)^-1 y
        self.X_train = X
        return self

    def predict(self, X):
        return self.kernel(X, self.X_train) @ self.alpha


xs = torch.sort(torch.rand(30, 1), dim=0).values
ysin = torch.sin(2 * torch.pi * xs).squeeze() + 0.1 * torch.randn(30)
krr = KernelRidge(lam=1e-2, gamma=20.0).fit(xs, ysin)
print("KRR train mse", ((krr.predict(xs) - ysin) ** 2).mean().item())
```

### C8. MLP via nn.Module
```python
class MLP(nn.Module):
    def __init__(self, d, h, k, out="sigmoid", p_drop=0.0, use_bn=False):
        super().__init__()
        layers = [nn.Linear(d, h)]
        if use_bn:
            layers.append(nn.BatchNorm1d(h))
        layers += [nn.ReLU(), nn.Dropout(p_drop), nn.Linear(h, h)]
        if use_bn:
            layers.append(nn.BatchNorm1d(h))
        layers += [nn.ReLU(), nn.Dropout(p_drop), nn.Linear(h, k)]
        if out == "sigmoid":
            layers.append(nn.Sigmoid())
        elif out == "softmax":
            layers.append(nn.Softmax(dim=1))
        self.layers = nn.ModuleList(layers)

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X


def train(model, loader, criterion, optimizer, n_epochs):
    for epoch in range(n_epochs):
        model.train()
        for Xb, yb in loader:
            optimizer.zero_grad()
            cost = criterion(model(Xb), yb)
            cost.backward()
            optimizer.step()
    return model


# binary
Xtr, Xte, ytr, yte = train_test_split(Xm.numpy(), ym.numpy(), test_size=0.2, random_state=0)
Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
ytr, yte = torch.tensor(ytr).reshape(-1, 1), torch.tensor(yte).reshape(-1, 1)
loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=16, shuffle=True)
net = MLP(2, 16, 1, out="sigmoid", p_drop=0.1, use_bn=True)
train(net, loader, nn.BCELoss(), optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-5), 60)
net.eval()
with torch.no_grad():
    print("MLP binary acc", ((net(Xte) > 0.5).float() == yte).float().mean().item())

# multiclass
Xtr, Xte, ytr, yte = train_test_split(Xc.numpy(), yc.numpy(), test_size=0.2, random_state=0)
Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
Ytr = torch.nn.functional.one_hot(torch.tensor(ytr), 3).float()
loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=16, shuffle=True)
net = MLP(2, 16, 3, out="softmax")
train(net, loader, CategoricalCrossEntropy(), optim.Adam(net.parameters(), lr=0.01), 60)
net.eval()
with torch.no_grad():
    print("MLP multiclass acc", (torch.argmax(net(Xte), dim=1) == torch.tensor(yte)).float().mean().item())

# regression
Xg, yg = make_regression(500, n_features=4, noise=10, random_state=0)
Xg = torch.tensor(StandardScaler().fit_transform(Xg), dtype=torch.float32)
yg = torch.tensor((yg - yg.mean()) / yg.std(), dtype=torch.float32).reshape(-1, 1)
loader = DataLoader(TensorDataset(Xg, yg), batch_size=32, shuffle=True)
net = MLP(4, 16, 1, out="none")
train(net, loader, nn.MSELoss(), optim.Adam(net.parameters(), lr=0.01), 40)
net.eval()
with torch.no_grad():
    print("MLP regression mse", nn.MSELoss()(net(Xg), yg).item())
```

### C9. Manual MLP (parameters as tensors)
```python
class ManualMLP:
    def __init__(self, d, h, lr=0.05, act=torch.relu):
        self.W1 = (torch.randn(d, h) * 0.5).requires_grad_()
        self.b1 = torch.zeros(h, requires_grad=True)
        self.W2 = (torch.randn(h, 1) * 0.5).requires_grad_()
        self.b2 = torch.zeros(1, requires_grad=True)
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.lr, self.act = lr, act

    def forward(self, X):
        H = self.act(X @ self.W1 + self.b1)
        return torch.sigmoid(H @ self.W2 + self.b2)

    def fit(self, X, y, n_epochs=30):
        for epoch in range(n_epochs):
            for i in torch.randperm(X.shape[0]):
                cost = bce(self.forward(X[i:i + 1]), y[i:i + 1])
                cost.backward()
                with torch.no_grad():
                    for prm in self.params:
                        prm -= self.lr * prm.grad
                        prm.grad.zero_()
        return self

    def predict(self, X):
        with torch.no_grad():
            return (self.forward(X) > 0.5).float()


mm = ManualMLP(2, 10).fit(Xm, ym.reshape(-1, 1))
print("ManualMLP acc", (mm.predict(Xm) == ym.reshape(-1, 1)).float().mean().item())
```

### C10. Early stopping
```python
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.counter, self.best_loss, self.early_stop, self.best_state = 0, None, False, None

    def __call__(self, tune_loss, model):
        if self.best_loss is None or tune_loss < self.best_loss - self.min_delta:
            self.best_loss = tune_loss
            self.counter = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def restore_best_weights(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


net = MLP(2, 64, 1, out="sigmoid")
Xa, Xb_, ya, yb_ = train_test_split(Xm, ym.reshape(-1, 1), test_size=0.3, random_state=1)
fit_loader = DataLoader(TensorDataset(Xa, ya), batch_size=32, shuffle=True)
tune_loader = DataLoader(TensorDataset(Xb_, yb_), batch_size=32)
opt, crit, es = optim.Adam(net.parameters(), lr=0.01), nn.BCELoss(), EarlyStopping(patience=5)
for epoch in range(300):
    net.train()
    for xb, yb in fit_loader:
        opt.zero_grad(); crit(net(xb), yb).backward(); opt.step()
    net.eval()
    tl = 0.0
    with torch.no_grad():
        for xb, yb in tune_loader:
            tl += crit(net(xb), yb).item() * xb.shape[0]
    tl /= len(tune_loader.dataset)
    es(tl, net)
    if es.early_stop:
        break
es.restore_best_weights(net)
print("early stop at epoch", epoch + 1)
```

### C11. K-means
```python
def kmeans(X, k, n_iter=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    centroids = X[torch.randperm(X.shape[0], generator=g)[:k]].clone()
    for _ in range(n_iter):
        D = torch.cdist(X, centroids)                       # (n,k) distances
        labels = torch.argmin(D, dim=1)
        new = torch.stack([X[labels == j].mean(dim=0) if (labels == j).any() else centroids[j]
                           for j in range(k)])
        if torch.allclose(new, centroids):
            break
        centroids = new
    inertia = ((X - centroids[labels]) ** 2).sum()
    return labels, centroids, inertia


Xb3, yb3 = make_blobs(300, centers=3, cluster_std=0.6, random_state=7)
lab, cen, ine = kmeans(torch.tensor(Xb3, dtype=torch.float32), 3)
from sklearn.metrics import adjusted_rand_score
print("kmeans ARI", adjusted_rand_score(yb3, lab.numpy()))
```

### C12. AdaBoost
```python
from sklearn.tree import DecisionTreeClassifier


class AdaBoost:
    def __init__(self, n_estimators=50):
        self.M = n_estimators

    def fit(self, X, y):                               # X numpy, y in {-1,+1} numpy
        n = X.shape[0]
        w = np.full(n, 1 / n)
        self.learners, self.alphas = [], []
        for m in range(self.M):
            stump = DecisionTreeClassifier(max_depth=1, random_state=0)
            stump.fit(X, y, sample_weight=w)
            pred = stump.predict(X)
            eps = np.sum(w * (pred != y))
            eps = np.clip(eps, 1e-10, 1 - 1e-10)
            alpha = 0.5 * np.log((1 - eps) / eps)
            w = w * np.exp(-alpha * y * pred)
            w = w / w.sum()
            self.learners.append(stump)
            self.alphas.append(alpha)
        return self

    def predict(self, X):
        agg = sum(a * l.predict(X) for a, l in zip(self.alphas, self.learners))
        return np.where(agg > 0, 1, -1)


Xa_, ya_ = make_classification(500, n_features=2, n_informative=2, n_redundant=0, random_state=42,
                               class_sep=0.5, flip_y=0.05)
ya_pm = np.where(ya_ == 1, 1, -1)
Xtr_, Xte_, ytr_, yte_ = train_test_split(Xa_, ya_pm, random_state=0)
ab = AdaBoost(100).fit(Xtr_, ytr_)
print("AdaBoost test acc", (ab.predict(Xte_) == yte_).mean(),
      " single stump", (DecisionTreeClassifier(max_depth=1).fit(Xtr_, ytr_).predict(Xte_) == yte_).mean())
```

### C13. Bagging
```python
from sklearn.utils import resample


def bagging_fit(X, y, n_estimators=50):
    ests = []
    for i in range(n_estimators):
        Xr, yr_ = resample(X, y, random_state=i)           # bootstrap (with replacement)
        ests.append(DecisionTreeClassifier(random_state=0).fit(Xr, yr_))
    return ests


def bagging_predict(ests, X):
    votes = np.column_stack([e.predict(X) for e in ests])  # (n, n_estimators)
    return np.array([np.bincount(row).argmax() for row in votes])


ests = bagging_fit(Xtr_, np.where(ytr_ == 1, 1, 0))
print("Bagging acc", (bagging_predict(ests, Xte_) == np.where(yte_ == 1, 1, 0)).mean())
```

### C14. Gradient boosting (regression)
```python
from sklearn.tree import DecisionTreeRegressor


class GradientBoostingReg:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=2):
        self.M, self.lr, self.max_depth = n_estimators, lr, max_depth

    def fit(self, X, y):
        self.f0 = y.mean()
        pred = np.full(len(y), self.f0)
        self.trees = []
        for m in range(self.M):
            resid = y - pred                           # negative gradient of 1/2 (y-f)^2
            t = DecisionTreeRegressor(max_depth=self.max_depth).fit(X, resid)
            pred = pred + self.lr * t.predict(X)
            self.trees.append(t)
        return self

    def predict(self, X):
        out = np.full(X.shape[0], self.f0)
        for t in self.trees:
            out = out + self.lr * t.predict(X)
        return out


Xgb = np.random.rand(300, 1) * 6
ygb = np.sin(Xgb[:, 0]) + 0.1 * np.random.randn(300)
gbr = GradientBoostingReg().fit(Xgb, ygb)
print("GB reg mse", np.mean((gbr.predict(Xgb) - ygb) ** 2))
```

### C15. K-fold CV from scratch
```python
def kfold_indices(n, k, seed=0):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    folds = torch.tensor_split(perm, k)
    for i in range(k):
        val = folds[i]
        tr = torch.cat([folds[j] for j in range(k) if j != i])
        yield tr, val


scores = []
for tr, va in kfold_indices(Xr.shape[0], 5):
    sc_mean, sc_std = Xr[tr].mean(0), Xr[tr].std(0)            # fit scaler on TRAIN fold only
    Xtr_f, Xva_f = (Xr[tr] - sc_mean) / sc_std, (Xr[va] - sc_mean) / sc_std
    mdl = LinearRegressionSGD(lr=0.01, n_epochs=10).fit(Xtr_f, yr[tr])
    scores.append(((mdl.predict(Xva_f) - yr[va]) ** 2).mean().item())
print("CV mse", np.round(scores, 3), "mean", np.mean(scores))
```

### C16. StandardScaler + PCA
```python
class StandardScalerT:
    def fit(self, X):
        self.mean_, self.std_ = X.mean(dim=0), X.std(dim=0, unbiased=False)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class PCAT:
    def __init__(self, n_components):
        self.k = n_components

    def fit(self, X):
        self.mean_ = X.mean(dim=0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / (X.shape[0] - 1)
        evals, evecs = torch.linalg.eigh(cov)                  # ascending
        order = torch.argsort(evals, descending=True)
        self.explained_variance_ = evals[order][: self.k]
        self.explained_variance_ratio_ = evals[order][: self.k] / evals.sum()
        self.components_ = evecs[:, order][:, : self.k].T      # (k,d)
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


from sklearn.decomposition import PCA as SkPCA
Xp = torch.tensor(np.random.randn(200, 5) @ np.random.randn(5, 5), dtype=torch.float32)
mine = PCAT(2).fit(Xp)
sk = SkPCA(2).fit(Xp.numpy())
print("PCA var ratio match", np.allclose(mine.explained_variance_ratio_.numpy(), sk.explained_variance_ratio_, atol=1e-4))
```

### C17. Silhouette from scratch
```python
def silhouette(X, labels):
    D = torch.cdist(X, X)
    n = X.shape[0]
    s = torch.zeros(n)
    for i in range(n):
        same = (labels == labels[i])
        same[i] = False
        if same.sum() == 0:
            continue
        a = D[i][same].mean()
        b = min(D[i][labels == c].mean() for c in labels.unique() if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return s.mean()


from sklearn.metrics import silhouette_score
Xt3 = torch.tensor(Xb3, dtype=torch.float32)
print("silhouette match", np.isclose(silhouette(Xt3, lab).item(), silhouette_score(Xb3, lab.numpy()), atol=1e-4))
```

### C18. Gaussian mixture via EM (k-means init)
```python
def gmm_em(X, K, n_iter=100):
    n, d = X.shape
    _, mu, _ = kmeans(X, K)                                  # k-means init (random init + identity cov -> poor local optimum)
    cov = torch.stack([torch.eye(d) for _ in range(K)])
    pi = torch.full((K,), 1 / K)
    for _ in range(n_iter):
        # E-step: responsibilities gamma_ik
        logp = torch.stack([torch.distributions.MultivariateNormal(mu[k], cov[k]).log_prob(X)
                            for k in range(K)], dim=1) + torch.log(pi)
        gamma = torch.softmax(logp, dim=1)                   # (n,K)
        # M-step
        Nk = gamma.sum(0); pi = Nk / n
        mu = (gamma.T @ X) / Nk[:, None]
        cov = torch.stack([((gamma[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / Nk[k]
                           + 1e-6 * torch.eye(d) for k in range(K)])
    return gamma, mu, cov, pi


gam, mu, cv, pi = gmm_em(Xt3, 3)
print("GMM ARI", adjusted_rand_score(yb3, gam.argmax(1).numpy()))
```

### C19. kNN from scratch
```python
def knn_predict(X_train, y_train, X_new, k=5):
    D = torch.cdist(X_new, X_train)
    idx = torch.topk(D, k, largest=False).indices          # (m,k) neighbour ids
    neigh = y_train[idx]                                    # (m,k)
    return torch.mode(neigh, dim=1).values


Xk3 = torch.tensor(Xb3, dtype=torch.float32)
print("kNN acc", (knn_predict(Xk3, torch.tensor(yb3), Xk3) == torch.tensor(yb3)).float().mean().item())
```
