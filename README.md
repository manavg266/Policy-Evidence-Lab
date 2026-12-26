# Policy Evidence Lab

Tools to test whether a public scheme made a difference, and how far the answer can be trusted.

## Run it

    pip install -r requirements.txt
    python make_sample.py      # optional: rebuilds the sample data
    pytest                     # checks the method
    streamlit run app.py

## What it does

- Tests many results at once with difference-in-differences on village averages
- Allows for background factors with a regression and HC3 errors
- Corrects for testing many results (Holm's method)
- Splits results by group, such as near and far villages
- Checks whether groups were alike at the start and already moving apart
- Works out how many villages a future survey needs

## How it was checked

The tests compare the results with SciPy and statsmodels. They also build 120 invented surveys with no true
effect on reading, and check that the 95% range includes zero about 95 times in 100.

## Limits

- It assumes both groups would have changed in the same way without the scheme.
- An unclear result means the data cannot settle the question, not that the scheme failed.
- Choose settings before looking at results.

## Data

`sample_survey.csv` is invented. The true effects are listed in `make_sample.py`. For your own file, use one row
per household per round, and remove names, phone numbers and ID numbers first.
