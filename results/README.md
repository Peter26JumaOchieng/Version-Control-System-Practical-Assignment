# Regression Model Results

The generated comparison in `regression_model_comparison.csv` reports MAE and RMSE for seven regression models evaluated against `Sales` and `Order Item Quantity`.

## Validation Summary

- No near-zero test-MAE scores were found.
- No large train/test generalization gaps were found.
- All 14 model-target combinations passed the suspicious-score validation.

## Key Findings

- **Sales:** Extreme Gradient Boosting and Random Forest had the lowest test RMSE, both approximately `63.02`.
- **Order Item Quantity:** Random Forest had the lowest test MAE (`0.670`) and test RMSE (`1.055`).
