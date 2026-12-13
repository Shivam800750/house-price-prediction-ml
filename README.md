# AI House Price Prediction System

An end-to-end machine learning application that predicts median house values using Simple Linear Regression and provides an interactive Streamlit web interface.

## Project Objective

To understand and implement the complete machine learning lifecycle, from dataset acquisition and exploratory data analysis to model training, evaluation, serialization and local deployment.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Dataset

California Housing Dataset, based on historical California census data.

- Total observations: 20,640
- Available input features: 8
- Selected feature: Median household income
- Target variable: Median house value
- Training samples: 16,512
- Testing samples: 4,128

## Machine Learning Workflow

Dataset Acquisition → Data Inspection → Train-Test Split → Exploratory Data Analysis → Feature Selection → Baseline Model → Linear Regression → Model Evaluation → Error Analysis → Model Serialization → Streamlit Application

## Model Performance

| Metric | Baseline | Linear Regression |
|---|---:|---:|
| MAE | $90,606.85 | $62,990.87 |
| RMSE | $114,485.64 | $84,209.01 |
| R² | -0.0002 | 0.4589 |

The Linear Regression model reduced mean absolute error by approximately 30.48% compared with the baseline model.

## Application Features

- Interactive household income slider
- Real-time house value prediction
- Model performance dashboard
- Saved model inference
- User-friendly web interface

## Installation

Create a Python virtual environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Train and save the model:

```bash
python main.py
```

Launch the application:

```bash
python -m streamlit run app.py
```

## Limitations

- Uses only one predictive feature.
- Trained on historical California census data.
- Recorded target values are capped.
- Cannot reliably estimate current individual property prices.
- Geographical generalization has not been independently validated.

## Future Improvements

- Multiple Linear Regression
- Ridge and Lasso regularization
- Feature engineering
- Cross-validation
- Random Forest and Gradient Boosting
- REST API integration
- Docker containerization
- Cloud deployment

## Live Application

[Launch House Price Prediction App](https://shivam-house-price-prediction.streamlit.app/)

The application is deployed on Streamlit Community Cloud
and supports interactive machine learning inference.

## Author

Shivam Kumar

Machine Learning and AI Engineering Project Series — Project 01