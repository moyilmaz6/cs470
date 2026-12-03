# Learning to Filter Spam with SGD

## Project and algorithm

**Algorithm:** Stochastic Gradient Descent (SGD) for convex optimization.
**Model:** Logistic regression with an L2 weight penalty.
**Language:** Python. All model code and tests are in one Jupyter notebook.

## Problem being solved

Classify SMS messages as spam or legitimate. The model learns from labeled
messages, then scores new messages. The playground lets us test examples,
inspect influential words, and demonstrate a supervised correction.

TF-IDF converts text into numerical features. Our SGD loop updates the model
using one training message at a time. Mini-batch and full-batch versions show
how the amount of data used per update changes training behavior.

## Software requirements

- Python 3.11 or later.
- JupyterLab, or VS Code with its Python and Jupyter extensions.
- NumPy, SciPy, scikit-learn, Matplotlib, ipykernel, and ipywidgets.
- Package versions are specified in `spam-sgd-playground/requirements.txt`.

The dataset is included. Running the demo requires no account or data download.
An internet connection is needed to install packages if they are not installed.

## Installation and setup

From the repository root on Windows, create an environment and install packages:

```powershell
cd spam-sgd-playground
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.
In VS Code, open the project folder and select the `.venv` Python environment
as the notebook kernel.

Keep `data/` beside the notebook. Its files contain the messages and attribution.

## Running the demo

1. Open [spam-sgd-playground.ipynb](spam-sgd-playground/spam-sgd-playground.ipynb).
2. Select the Python environment where you installed the requirements.
3. Choose **Restart Kernel and Run All** to reproduce training and results.
4. Go to **Section 6** and run the normal-message and spam-message examples.
5. Type your own message into the interactive panel and click **Analyze**.
6. To demonstrate learning, choose a verified label and click **Show correction**.

Training can take tens of seconds. If interactive controls are unavailable,
edit the `MESSAGE`, `THRESHOLD`, and correction settings in the plain code cell.
No separate Python script is required.

## Running the tests

Run the notebook through **Section 7: Verification and limits**, then execute
its final code cell. The five tests are embedded in the notebook and use
Python's standard `unittest` library. They reuse the trained model, so run the
previous cells first. Expected output ends with:

```text
Ran 5 tests in ...s

OK
```

The checks cover the analytic gradient, duplicate removal and separate data
splits, training vocabulary, held-out learning, reproducibility, and correction
behavior. A failed check displays an error instead of `OK`.

## Expected output

- Counts of training, validation, and test messages.
- Training-loss curves for SGD, mini-batch learning, and full-batch GD.
- A slice through the convex training objective.
- A confusion matrix showing correct labels, false alarms, and missed spam.
- Accuracy, spam precision, recall, and F1 on the held-out test set.
- Message scores, predicted labels, and word-contribution charts.
- Before-and-after scores for a supervised correction.

The saved run uses 3,611 training messages, 774 validation messages, and 774 test
messages. It reaches about **93% spam precision** and **83% spam recall**, with
6 false alarms and 16 missed spam messages. Precision measures how many flagged
messages really are spam; recall measures how much actual spam is caught.
The included normal example is labeled legitimate, and the prize-message example
is labeled spam. Fixed seeds make the results reproducible, though minor numerical
differences can occur between software versions.

## Components implemented and libraries used

**Implemented in notebook cells:** logistic loss, its analytic gradient, the
SGD/mini-batch/full-batch training loop, evaluation metrics, validation threshold
selection, message explanations, supervised corrections, plots, and tests.
No external optimizer or classifier trains the model.

| Library | Supporting role |
|---|---|
| NumPy | Arrays and numerical calculations |
| SciPy | Sparse matrices and a numerically stable sigmoid |
| scikit-learn | TF-IDF features and stratified data splitting |
| Matplotlib | Charts and visual explanations |
| Jupyter/IPython | Notebook execution and output display |
| ipywidgets | Optional message controls |
| unittest | Runs the checks written in the notebook |

## Data and evaluation

Data: [SMS Spam Collection](https://doi.org/10.24432/C5CC84), Almeida and Hidalgo
(2011), UCI Machine Learning Repository, CC BY 4.0. The original message file is
included unchanged. See `spam-sgd-playground/data/SOURCE.txt` and the original
`spam-sgd-playground/data/readme` for attribution.

Duplicate normalized messages are removed before a stratified 70% training,
15% validation, and 15% test split. Only training text builds the vocabulary.
Validation F1 selects the threshold; the test set reports final performance.

## Known limitations

- The historical dataset does not establish protection against current scams.
- Random test splits do not measure performance on future spam campaigns.
- Text-only features miss sender reputation and actual link destinations.
- False alarms and missed spam still occur; scores are not calibrated risk probabilities.
- Corrections need verified labels and update a copy, not the benchmark model.
- The fixed training settings are a demonstration, not a tuned speed comparison.
- Convex training loss does not guarantee correct labels on new messages.

## Video deliverable

Record about five minutes: introduce the problem, explain the implementation,
run both message examples and a correction, then discuss results and limitations.
The video must show actual execution. Submit it separately from this source folder.
