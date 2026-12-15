# 2–3 minute Loom walkthrough script

**0:00–0:20 | Introduction**
Hi, I’m presenting my solution for the Spotter Freight Rate Prediction assessment. The goal is to predict freight rates for unseen loads and produce the fixed December scenario chart.

**0:20–0:45 | Data exploration**
The development dataset contains 48,000 labeled rows from January to October 2025. The target is posted_rate. I checked missing values and found 300 missing weights and 374 missing market-index values. I excluded load_id from model features because it is an identifier, not a meaningful predictor.

**0:45–1:20 | Feature engineering and model**
I used pickup, delivery and equipment as categorical features, along with endpoint coordinates, distance and weight. I extracted month, weekday, day of year and week number from the date, and added distance per 1,000 pounds. I selected CatBoost because it handles categorical features directly and supports missing numerical values.

**1:20–1:50 | Validation**
I used a chronological split: January through August for training and September through October for holdout validation. This better simulates predicting future freight loads than a random split. The holdout MAE was approximately $111.72, RMSE was $634.89, R-squared was 0.8269 and MAPE was 4.93%.

**1:50–2:20 | Outputs and code**
After validation, I retrained the model on all 48,000 labeled rows. The pipeline generated 12,000 validation predictions and 31 December predictions. The provided scorer confirmed the required row counts, IDs, positive rates and December dates, and generated the December chart.

**2:20–2:40 | Closing**
The repository includes the training and prediction script, dependencies, input data, prediction output, trained model, validation metrics, scorer and report. Thank you.
