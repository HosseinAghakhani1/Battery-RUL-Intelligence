Battery RUL Intelligence

Author: Hossein Aghakhani

Project Overview

Machine learning for lithium-ion battery remaining useful life (RUL) prediction, with applications in automotive predictive maintenance and battery health monitoring.

Experimental Results

ModelMAPE (%)SensorTrees18.70Optimized ExtraTrees19.92ExtraTrees21.96Gradient Boosting24.78XGBoost25.47Ridge Regression54.24 

Best Model Performance

MAPE: 18.70%

RMSE: 8.57 cycles

MAE: 7.07 cycles

Dataset and Validation

NASA Lithium-Ion Battery Aging Dataset

Batteries: B0005, B0006, B0018

Leave-One-Battery-Out validation

End-of-life threshold: 1.4 Ah

Technologies

Python

NumPy

Pandas

SciPy

Scikit-learn

XGBoost

GitHub Actions

Applications

Electric vehicle battery health monitoring

Remaining useful life estimation

Automotive predictive maintenance

Limitations

Evaluation is limited to three battery cells. Further independent validation is required before industrial deployment.

Project Status

Functional research prototype with automated experimental evaluation on real battery aging data.
