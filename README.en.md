# gozetimli-ogrenme

**Is your model's score real? A Python library, written from scratch in NumPy with Turkish naming, for classification and regression metrics, cross-validation and data leakage experiments. Checked against scikit-learn with 562 tests.** · [Türkçe](README.md)

![Cross-validation with and without data leakage](docs/sizinti-sahte-basari.png)

On purely random data, selecting features outside the cross-validation loop makes a model report 73% accuracy. Done properly, the same setup gives 53%, a coin toss. When measurements of the same person land in both training and test folds, the score reads 100%; split by person, it falls to 54%.

```bash
git clone https://github.com/FlyerFukas/gozetimli-ogrenme.git
cd gozetimli-ogrenme
pip install -e ".[test]"
python ornekler/03-sizinti-karsilastirmasi.py   # measures three leakage scenarios
pytest -q                                       # 562 passed
```

## What is inside

- 18 classification and 13 regression metrics, with notes on when not to use each one.
- 7 cross-validation strategies, including grouped and time series splits, plus nested CV. They work with scikit-learn's `cross_val_score`.
- Split criteria for trees (entropy, Gini, gain ratio) and the arithmetic behind AdaBoost and XGBoost.
- Decision tables for choosing a metric, in [dokuman/](dokuman/) (Turkish).

The library needs only NumPy. scikit-learn is used by the tests and examples. For production work use scikit-learn, which is faster; this code is here so you can read how each number is computed.

Function names are Turkish, and every docstring gives the English term: `duyarlilik` is recall, `kesinlik` is precision.

## Background

I worked through the supervised learning notes of Atıl Samancıoğlu's machine learning course and recomputed every hand calculation. Five did not hold, and they are [listed with the corrected values](dokuman/KAYNAK-NOTLARI.md). The course material itself is not in this repo.

Companion library: [gozetimsiz-ogrenme](https://github.com/FlyerFukas/gozetimsiz-ogrenme) for clustering, PCA and anomaly detection.

## Licence

Source-available. Free for noncommercial use under [PolyForm Noncommercial 1.0.0](LICENSE); commercial use needs a licence, see [COMMERCIAL.md](COMMERCIAL.md).
