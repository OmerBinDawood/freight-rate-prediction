# Freight rate prediction

Predicts the posted rate for 12,000 loads in November and December 2025, trained on January to October.

## Run

```bash
python -m pip install -r requirements.txt
python explore.py       # data problems and quote_signal by month
python backtest.py      # compare options on later months, writes backtest_results.csv
python extra_checks.py  # quote_signal, new cities, error by load type, price ranges, flat-rate case
python -m pytest -q     # tests, no data files needed
python predict.py       # writes validation_predictions.csv and december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Tested on Python 3.13. Versions are pinned because newer scikit-learn builds slightly different trees (typical change 0.1%).

The assessment's CSV files are not in this repository. Put these four in `data/` first: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Files

- `model.py`: cleaning, features and the model
- `explore.py`: data checks behind the report
- `backtest.py`: train on earlier months, test on later ones
- `extra_checks.py`: checks beyond the main backtest
- `test_model.py`: tests on made-up loads
- `predict.py`: final training and predictions
- `score.py`: Spotter's scorer, unchanged
- `Report.pdf`: approach, results and the December chart
- `validation_predictions.csv`: the 12,000 predictions
