# Version 1: ML analysis

## Setup
1. `pip install -r requirements.txt`
2. Download the UCI *Student Performance* dataset (https://archive.ics.uci.edu/dataset/320/student+performance) and put `student-mat.csv` (and optionally `student-por.csv`) in `dataset/`. Files are `;` separated.
3. Run in order (from this folder):
   ```
   python train.py mat      # compares models with cross-validation, saves pipelines to saved_model/
   python evaluate.py mat   # test-set metrics + confusion matrices
   jupyter notebook notebooks/analysis.ipynb
   ```

## Design decisions
- **Early vs late stage:** the *early* model excludes G1/G2; the *late* model includes them. Compare both honestly.
- **Support label:** `G3 < 10` (out of 20) means "may benefit from additional support". It is an indicator for teachers, not a judgement.
- **No leakage:** preprocessing (impute, scale, one-hot) lives inside a scikit-learn `Pipeline` fitted on training data only. The saved `.joblib` is the whole pipeline, so V2's API can feed it raw columns.
- **Model selection** uses cross-validation on the training split; the test set is used only in `evaluate.py`.
