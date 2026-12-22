# Heart Disease Classification

I compared four classifiers (KNN, logistic regression, a linear SVM and an RBF SVM) on the UCI Heart Disease dataset to see which one predicts heart disease best, and how much the preprocessing matters. This started as a course assignment for MITS 6800.

## The data

303 patients, 13 features (age, sex, chest pain type, resting blood pressure, cholesterol, max heart rate and so on). The target is whether the patient has heart disease: 165 patients without it and 138 with it, so the classes are reasonably balanced. There are no missing values. I held out 30% of the patients (91) as a test set, using a stratified split so both sets keep the same class mix.

## What I did

1. Looked at the data: class balance, feature types, missing values.
2. Built a preprocessing pipeline: standard scaling for the 5 numeric features and one-hot encoding for the 8 categorical ones (30 columns after encoding).
3. Trained KNN twice, once on the raw features and once after scaling and encoding, to see what preprocessing actually does.
4. Trained L1-regularized logistic regression, a linear SVM and an RBF SVM.
5. Compared them with accuracy, precision, recall, F1, confusion matrices and ROC curves.

## Results (30% held-out test set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=5), raw features | 0.681 | 0.688 | 0.537 | 0.603 |
| KNN (k=5), scaled + one-hot encoded | 0.835 | 0.842 | 0.780 | 0.810 |
| Logistic regression (L1, liblinear) | 0.846 | 0.865 | 0.780 | 0.821 |
| Linear SVM | 0.846 | 0.865 | 0.780 | 0.821 |
| RBF SVM | 0.813 | 0.786 | 0.805 | 0.795 |

AUC: 0.908 for the linear SVM and 0.907 for the RBF SVM. Plain logistic regression with default settings scored 0.835 accuracy and 0.815 F1.

## What I took from it

- Preprocessing mattered more than the choice of model. Scaling and encoding took KNN from 68% to 83.5% accuracy without changing the algorithm.
- The two linear models matched or beat the RBF SVM. With only 303 rows, a more flexible model didn't help.

## Limitations

- The test set is 91 patients, so one or two patients move accuracy by about a point. The gaps between the top models are too small to say one is really better.
- The KNN results above use the default k=5. I also tried k from 1 to 50 and scored each on the same test set. k=5, 9 and 10 tied at 0.835 accuracy. That sweep isn't proper tuning, because it uses the test set. Cross-validation on the training data would be the right way to choose k.
- This is an educational dataset and not a clinical tool.

## Run it

```
pip install -r requirements.txt
jupyter notebook heart_disease_classification.ipynb
```

Tools: Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Files

- `heart_disease_classification.ipynb`: the full notebook, with outputs
- `heartdisease.csv`: the dataset (UCI Heart Disease)
- `requirements.txt`
