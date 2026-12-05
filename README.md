# Stochastic Gradient Descent for Convex Optimization

This project demonstrates stochastic gradient descent (SGD) on a convex problem and compares it with full-batch gradient descent (GD).

Team members are Jeremiah Tanner, Jailin West, Kaden Hughes, Humza Almehmi, Briana Plummer and Mehmet Oguz Yilmaz.

The recorded demonstration is the file `video.mp4` in this submission.

## Problem

We use linear least-squares regression, which is a convex problem. The model predicts the fare of a New York City yellow taxi trip from the trip distance and the trip duration.

The data comes from the [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). We train on 8,100,066 trips from January to March 2024 and test on 2,837,419 trips from April 2024.

We keep only standard-rate trips. A trip is kept if the fare is between $3 and $200, the distance is between 0.1 and 50 miles, the duration is between 1 and 120 minutes and the average speed is between 1 and 70 mph. The fare must also be one that the 2024 taxi meter could produce.

## Algorithm

Both algorithms start with all weights at zero and minimize the average squared error over the training trips.

SGD picks one random trip at each step. It computes the prediction error on that trip and moves the weights a small step against the gradient of that error. The step size at step k is lr0 / (1 + k / tau), so the steps get smaller over time and the weights settle near the best solution. Each step costs O(d) work, where d is the number of weights.

GD uses every trip at each step. It averages the gradient over all n trips and then moves the weights with a fixed step size. Each step costs O(nd) work, so GD gets slower as the data grows.

## Language and requirements

The code is written in Python 3.13. We use [uv](https://docs.astral.sh/uv/) to manage Python and the packages. The packages are listed in `pyproject.toml` and their exact versions are pinned in `uv.lock`. They are NumPy, Numba, PyArrow, Matplotlib, JupyterLab and pytest. The data needs about 500 MB of disk space.

## Setup

First install uv. On macOS or Linux, run this command.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, run this command in PowerShell.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then run these two commands from the project folder. The first command installs Python 3.13 if it is missing and installs the exact package versions. The second command downloads the data.

```bash
uv sync
uv run python scripts/download_data.py
```

The download script saves four monthly data files of about 220 MB in total into `data/`. The first run of the notebook cleans these files and saves the cleaned trips in `data/` for later runs.

## Running the demo

Open the notebook with the command below. Then choose Run All Cells from the Run menu. A full run takes less than a minute.

```bash
uv run jupyter lab demo.ipynb
```

## Running the tests

Run the tests with the command below.

```bash
uv run pytest
```

The first test checks that the update direction used by both algorithms is the gradient of the loss for one example. The second test checks that SGD and GD both reach the exact least-squares solution on a small synthetic problem.

## Expected output

The notebook `demo.ipynb` is saved with the output of a full run on an Apple M4 laptop. The times will differ on other machines. All other numbers are fixed by the random seeds.

The Data section shows the number of trips before and after cleaning. The Algorithms section shows the source code of SGD and GD.

Test case 1 fits fare = b + w * miles and animates the path of both algorithms on the loss surface. SGD reaches b = $6.03 and w = $3.79 after 200,000 steps on single trips. GD reaches b = $6.00 and w = $3.84 after 200 passes over all trips. The exact solution is b = $6.00 and w = $3.83.

Test case 2 fits fare = b + w1 * distance + w2 * duration and plots the error against the number of passes over the data. SGD gets within 1% of the best possible loss after 0.06 passes. GD needs 17 passes to do the same.

The Scaling section measures the time each algorithm needs to get within 1% of the best possible loss on 10,000 to 8.1 million trips. GD is faster on small data. SGD becomes faster once there are a few hundred thousand trips and is more than 10 times faster on all 8.1 million trips.

The April 2024 predictions section tests the trained models on trips that were not used in training. Both SGD and GD have a mean absolute error of $0.69. Always predicting the average fare gives a mean absolute error of $8.18.

## Our code and libraries

We wrote SGD, GD and the step size schedule in `sgd_demo/algorithms.py`. We also wrote the loss in `sgd_demo/objective.py`, the data cleaning in `sgd_demo/data.py`, the experiments in `sgd_demo/experiments.py` and the figures in `sgd_demo/plots.py`. The notebook and `scripts/download_data.py` are also ours.

Numba compiles our Python loops to machine code so that both algorithms run at full speed. NumPy stores the data and computes the exact solution with `np.linalg.lstsq`, which we use only as a reference. PyArrow reads the data files. Matplotlib draws the figures and the animation. JupyterLab runs the notebook and pytest runs the tests.

## Limitations

The demo uses a single convex problem with three parameters. This problem is easy for GD, which needs fewer than 20 steps.

We chose the SGD step sizes by hand.

SGD keeps moving around the best solution and does not reach the precision of GD.

The stopping rule uses the exact solution, which is not known in practice.

SGD reads one random trip at each step. Its time per step grows when the data no longer fits in the CPU cache.

All times come from one machine and use a single CPU thread.
