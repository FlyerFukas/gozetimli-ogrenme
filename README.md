# Supervised Learning

<p align="center">
  <img src=".github/kapak.gif" alt="On random labels a leaky test reports 73 percent accuracy, a fair test 53 percent" width="100%">
</p>

<p align="center"><b>Is your model&#39;s score real? Metrics, cross-validation and data leakage experiments in plain NumPy.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial-0b2545" alt="license: PolyForm Noncommercial"></a>
  <a href="https://github.com/FlyerFukas/supervised-learning/actions/workflows/testler.yml"><img src="https://github.com/FlyerFukas/supervised-learning/actions/workflows/testler.yml/badge.svg" alt="tests"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/needs-NumPy%20only-013243" alt="needs: NumPy only"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#what-is-inside">What is inside</a> · <a href="dokuman/">Docs</a> · <a href="README.tr.md">Türkçe</a>
</p>

On purely random data, selecting features outside the cross-validation loop makes a model report 73% accuracy. Done properly, the same setup gives 53%, a coin toss. When measurements of the same person land in both training and test folds, the score reads 100%; split by person, it falls to 54%.

## Quick start

```bash
git clone https://github.com/FlyerFukas/supervised-learning.git
cd supervised-learning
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

Companion library: [unsupervised-learning](https://github.com/FlyerFukas/unsupervised-learning) for clustering, PCA and anomaly detection.

## Licence

Source-available. Free for noncommercial use under [PolyForm Noncommercial 1.0.0](LICENSE); commercial use needs a licence, see [COMMERCIAL.md](COMMERCIAL.md).
