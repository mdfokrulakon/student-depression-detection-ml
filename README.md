# Student Depression Detection with Machine Learning

This project uses student survey data and machine learning models to explore depression prediction.

## Notebooks

- `student-depression-detection-v1.ipynb` — baseline models and exploratory analysis.
- `student-depression-detection-v2.ipynb` — tuned classifiers, ensembles, calibration, and model comparison.

## Models

- Logistic Regression
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Decision Tree
- Support Vector Machine
- Random Forest
- Gradient Boosting
- Voting and stacking ensembles
- MLP-feature hybrid model

## Workflow

- Data loading and cleaning
- Missing-value and duplicate-row handling
- Target detection and label encoding
- Training and test splitting
- Numeric and categorical preprocessing
- Cross-validation and hyperparameter tuning
- Model evaluation and feature importance
- Saving the best model

## Dataset

The notebooks download `mkhairulmustaqim/student-depression-detection-dataset` with KaggleHub. The repository does not include the dataset files.

## Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy kagglehub joblib notebook
```

## Usage

```bash
git clone https://github.com/mdfokrulakon/student-depression-detection-ml.git
cd student-depression-detection-ml
jupyter notebook
```

Configure Kaggle access before running the notebooks outside Kaggle.

## Outputs

Running the notebooks can generate:

- Confusion matrices
- ROC and calibration curves
- Learning curves
- Feature importance charts
- Model comparison CSV
- `summary.json`
- `best_model.joblib`

## Responsible Use

This project is for research and learning only. Predictions must not replace assessment by qualified mental health professionals.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
