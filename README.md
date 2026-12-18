# Explainable & Fair Student Dropout Prediction

CS455 Big Data Analytics project by Youssef Ahmed and Shady Younis, MSA University. Supervised by Dr. Rabab Nabawy.

It predicts which students will withdraw from a course **after day 30**, using only their first 30 days, then explains each prediction (SHAP) and checks that the model treats groups of students fairly (Fairlearn).

## Files
| File | What it is |
|---|---|
| `Dropout_Project.ipynb` | The whole project, from raw data to results |
| `features.py` | The click-feature job, written for Spark and for Pandas |
| `bench.py` | The speed and memory test |
| `streamlit_app.py` | The dashboard |
| `data/` | Results saved by the notebook, read by the dashboard |
| `evidence/` | Row counts, file listings, Spark job and stage logs, every timing run, Spark UI screenshots |
| `requirements.txt` | Packages the dashboard needs |

## Results (test set, 5,337 enrolments)
| Model | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Baseline: Pandas + logistic regression | 0.222 | 0.609 | 0.325 | 0.602 |
| Spark logistic regression, all features | 0.291 | 0.505 | 0.370 | 0.683 |
| **Proposed: Spark random forest** | 0.297 | 0.615 | 0.401 | 0.701 |

Run on Google Colab: Python 3.13, Spark 4.2.1 in local mode, 2 cores, 13.6 GB of memory, seed 42.

## Run the notebook (Google Colab)
1. Download the OULAD dataset (`anonymisedData.zip`) from https://analyse.kmi.open.ac.uk/open_dataset
2. Open `Dropout_Project.ipynb` in Google Colab and upload the zip with the folder icon.
3. Runtime > Run all. It creates `project_outputs.zip`.

## Run the dashboard
The results of our run are already in `data/`.

    pip install -r requirements.txt
    streamlit run streamlit_app.py

To show a new run, replace the files in `data/` with the `.csv` files, `summary.json` and `evidence/row_counts.csv` from `project_outputs.zip`.

## Dataset
J. Kuzilek, M. Hlosta and Z. Zdrahal, "Open University Learning Analytics dataset," *Scientific Data*, vol. 4, 170171, 2017. doi: 10.1038/sdata.2017.171. Licence: CC BY 4.0. The dataset is not included in this repository.
