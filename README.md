# Student Depression Detection (ML)

A machine-learning study on detecting depression in students from survey-style features. The project compares **traditional**, **hybrid** and **tuned** models, and in V3 adds a rigorous evaluation framework: label-validity audit, nested cross-validation, statistical testing, calibration and uncertainty, explainability, fairness and robustness analysis.

> **Educational / research project. This is not a diagnostic tool and must not replace a qualified mental-health professional.** Model outputs are statistical associations, not causal or clinical risk factors.

**Dataset:** [Student Depression Detection Dataset (Kaggle, `mkhoirulmustaqim`)](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)
(4,464 rows after cleaning, 12 features, binary label `Depression`).
The notebooks download it automatically with `kagglehub`; the data is not stored in this repository.

---

## Versions

| Version | Notebook | What it contains |
|---|---|---|
| **V1** | `student-depression-detection-v1.ipynb` | Baseline pipeline: 7 traditional models (Logistic Regression, KNN, Naive Bayes, Decision Tree, SVM, Random Forest, Gradient Boosting) and 3 hybrids (soft voting, stacking, MLP-features + Random Forest). |
| **V2** | `student-depression-detection-v2.ipynb` | Randomized hyperparameter search, learning curve, reliability (calibration) plot, reload-and-predict demo. |
| **V3** | `student-depression-detection-v3.ipynb` | Research extension (branch `v3-research-extension`), described below. |

### Why V3 exists
A review of V1/V2 found issues that V3 addresses:

| Issue found | V3 response |
|---|---|
| Near-ceiling scores (about 99%) on 12 survey features, so the label itself may be rule-generated | Label-validity audit before any modelling |
| Best model chosen on the test set | Dev/test separation; test set used once |
| Top models differed by about one prediction | Repeated CV, bootstrap CIs, Friedman + Holm-corrected tests, practical-equivalence margin |
| Tuned CV scores were optimistic | Nested cross-validation |
| Duplicate rows in results tables | Results stored in keyed tables |
| Calibration was only plotted | Platt/isotonic calibration, ECE, Brier decomposition, selective prediction |
| Weighted F1 as the headline | Full metric set, primary metric MCC |

---

## V3 framework

1. **Label and leakage audit:** single-feature baselines, depth-limited trees, leave-one-feature-out, conflicting-label check, with an automatic verdict.
2. **EDA:** target and feature distributions, mixed-type association matrix (Pearson / Cramér's V / correlation ratio), VIF, Holm-corrected feature-target tests.
3. **Model zoo (repeated stratified CV):** Logistic Regression, SVM, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM, soft voting, stacking.
4. **Statistical comparison:** Friedman test, Nadeau-Bengio corrected resampled t-test and Wilcoxon (Holm-corrected), effect sizes, practical-equivalence margin (0.01 MCC).
5. **Feature engineering and selection ablation:** stateless engineered features; mutual-information, L1 and RFE selection fitted inside each fold; pre-specified decision rule.
6. **Nested CV tuning** and final model chosen without using the test set.
7. **One-shot test evaluation:** bootstrap CIs for 14 metrics, exact McNemar tests, ROC / PR / confusion matrix.
8. **Threshold optimisation:** default, Youden J, F2, cost-based, 90%-sensitivity screening.
9. **Calibration and uncertainty:** ECE, Murphy decomposition, bootstrap-ensemble disagreement, risk-coverage curves, human-review flag.
10. **Explainability:** permutation importance, SHAP (global, dependence, local), PDP/ICE, ALE, plus stability across folds, bootstraps and models.
11. **Fairness:** subgroup TPR/FPR/selection rate, demographic parity, equal opportunity, equalised-odds gaps with CIs, and a fairness-through-unawareness experiment.
12. **Robustness (simulated):** missing values, noise, outliers, feature neutralisation, prevalence shift, and a leave-one-division-out proxy for geographic shift.
13. **Efficiency:** training time, latency, model size, memory, lightweight-model selection.

**Primary metric:** Matthews correlation coefficient (MCC), chosen because accuracy and weighted F1 are dominated by the majority class. PR-AUC, sensitivity, specificity, balanced accuracy, ROC-AUC, F1, kappa, Brier score and log loss are also reported.

---

## How to run

### On Kaggle (recommended)
1. Create a new notebook and import `student-depression-detection-v3.ipynb` (File, then Import Notebook).
2. Turn **Internet on** in the notebook settings.
3. Click **Run All**. A full run can take roughly 15-40 minutes on Kaggle CPUs.
4. Read **Section 2 (audit verdict)** first.
5. Download the notebook with its outputs, and the `results/` folder.

### Locally
```bash
git clone https://github.com/mdfokrulakon/student-depression-detection-ml.git
cd student-depression-detection-ml
pip install -r requirements.txt
jupyter notebook student-depression-detection-v3.ipynb
```
Kaggle credentials are needed for `kagglehub` to download the dataset. To use a local copy instead, set `SDD_DATA_FILE=/path/to/file.csv` before launching Jupyter.

### Optional environment variables
| Variable | Effect |
|---|---|
| `SDD_FAST=1` | Quick smoke test with fewer folds, trees and bootstraps. **Not for reported results.** |
| `SDD_DATA_FILE` | Path to a local CSV (skips `kagglehub`). |
| `SDD_OUT` | Output folder (default `results/`, or `/kaggle/working/results` on Kaggle). |

---

## Outputs

Running V3 writes:

```
results/
├── figures/            # 23 figures at 300 DPI + captions.json
├── tables/             # CSV tables (CV folds, tests, calibration, fairness, robustness, ...)
├── metrics/            # audit.json, run_metadata.json, final_model_params.json
├── experiment_logs/    # audit tree rules
├── RESULTS_SUMMARY.md  # auto-generated from the actual run
└── final_model_v3.joblib
```
`RESULTS_SUMMARY.md` is assembled from the computed tables, so reported numbers always match the code.

---

## Results

Results are **not hand-written here**. After running V3, copy the relevant tables from `results/RESULTS_SUMMARY.md` into this section, including the label-audit verdict.

| Item | Status |
|---|---|
| Label-validity audit verdict | _pending full run_ |
| Final model and test metrics (with 95% CI) | _pending full run_ |
| Model comparison (Friedman / pairwise) | _pending full run_ |
| Fairness and robustness summary | _pending full run_ |

---

## Limitations

- Single dataset with no external validation. The leave-one-division-out analysis is only a proxy for distribution shift.
- Dataset provenance, population and how the `Depression` label was defined must be documented from the source before any scientific claim.
- If the audit shows red flags, high accuracy may reflect how the data were generated rather than real predictability.
- Subgroup estimates can be unstable when groups are small. Robustness experiments are simulated.
- Feature importance describes what a model uses, not causes of depression.

---

## Repository structure

```
.
├── student-depression-detection-v1.ipynb
├── student-depression-detection-v2.ipynb
├── student-depression-detection-v3.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT. See `LICENSE`.

## Author

Md Fokrul Akon ([@mdfokrulakon](https://github.com/mdfokrulakon))

## Citation

If you use this work, please cite the repository (a `CITATION.cff` will be added with the paper).
