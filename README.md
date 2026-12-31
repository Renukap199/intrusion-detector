# Network Attack Detector

Classifies network connections as normal or attack with a Random Forest,
and shows which features the model relies on. A learning project.

![Output](screenshot.png)

## Results (NSL-KDD test set, KDDTest+)
| Accuracy | Precision | Recall |
|---|---|---|
| 77.3% | 96.7% | 62.2% |

When it flags an attack it is usually right, but it misses many attacks.

## Dataset
NSL-KDD (Canadian Institute for Cybersecurity), files taken from
https://github.com/defcom17/NSL_KDD. It is an old research dataset.

## Tech stack
Python, pandas, scikit-learn, Streamlit

## Run it
Double-click `run.bat` (Windows), or `pip install -r requirements.txt` then `streamlit run app.py`.
