# Classifying cars by model-year era

Aadrito Hossain and Ayush Khandelwal· Applied Statistics and Data Science I

Can fuel economy, displacement, horsepower, weight, acceleration and cylinder count distinguish cars from three model-year eras? On 398 cars, the best observed models classified **71.9%** of held-out cars correctly, compared with **46.2%** when always predicting the largest era.

## How did cars change across eras?

| Model years | Cars | Mean MPG | Mean horsepower | Mean weight (lb) |
|---|---|---|---|---|
| 1970–73 | 125 | 18.5 | 127.1 | 3,273 |
| 1974–79 | 184 | 22.8 | 100.5 | 3,007 |
| 1980–82 | 89 | 31.9 | 80.1 | 2,471 |

![Distributions of city fuel economy across three model-year eras](figures/mpg_by_era.png)

Average fuel economy rose by 13.4 MPG from the earliest to the latest era, while average weight fell by about 800 pounds. The distributions still overlap.

## How accurately can we identify the era?

| Classifier | Accuracy | Macro F1 |
|---|---|---|
| Ridge classifier | 64.6% | 0.646 |
| Logistic degree 1 | 68.6% | 0.688 |
| Logistic degree 2 | 70.4% | 0.704 |
| Logistic degree 3 | 71.9% | 0.716 |
| Logistic degree 4 | 71.4% | 0.713 |
| Year model degree 1 | 69.6% | 0.698 |
| Year model degree 2 | 71.9% | 0.720 |
| Year model degree 3 | 71.1% | 0.711 |

![Mean held-out accuracy for eight models and the majority-class baseline](figures/era_accuracy.png)

Direct classifiers predict one of three era labels. Year models predict probabilities for individual model years and sum those probabilities within each era. The degree-three direct model and degree-two year model tied on mean accuracy to one decimal place. Macro F1 gives each era equal weight.

![Held-out confusion matrix for degree-three logistic regression](figures/era_confusion.png)

Of the 125 cars from 1970–73, the degree-three direct model correctly classified 85; of the 89 cars from 1980–82, it correctly classified 57. Each row shows where cars from one observed era were assigned.

## Which characteristics recur across resamples?

| Linear logistic model | Accuracy | Macro F1 |
|---|---|---|
| L1 | 68.1% | 0.682 |
| L2 | 68.6% | 0.688 |
| Reduced L2 | 68.4% | 0.686 |

With the full-data L1 penalty fixed, each of the six predictor groups entered the model in at least 99.95% of 2,000 stratified bootstrap resamples. Weight and displacement had a correlation of 0.93. The selection rates alone give little basis for choosing between them. Repeating feature selection within the training folds produced a reduced L2 model with essentially the same accuracy as full L2.

![Standardized coefficient contrasts for late versus early cars](figures/coefficient_stability.png)

The dots show fitted changes in log odds for a one-standard-deviation increase in each continuous predictor, holding the others fixed. The lines span the middle 95% of the bootstrap estimates.

## Run the analysis

From the repository root:

```sh
python -m pip install -r requirements.txt
jupyter lab Auto_MPG_Era_Analysis.ipynb
```

Sections 1 and 2 load the bundled raw records and show the initial distributions. Section 3 continues the exploration with era classification and feature stability using the same cars. Run the cells in order to regenerate the figures and CSV tables. Five stratified outer folds evaluate predictions on held-out cars. Five inner folds tune the penalty. The pipelines fit median horsepower imputation and scaling on the training data. Feature selection uses 200 additional resamples inside each outer training fold.

- [Era analysis](Auto_MPG_Era_Analysis.ipynb) — descriptive plots, model comparisons, predictor correlations, regularization and bootstrap stability.
- [Results tables](results/) — era summaries, model scores, confusion counts, fold-level performance and bootstrap estimates.
