I-Powered Manufacturing Efficiency Classification System

A multi-class machine learning framework that classifies production efficiency into High, Medium, and Low operational states using sensor, production, and 6G network data — with explainable, operator-ready recommendations.


Headline results: 99.97% accuracy · 99.80% macro F1 · 7 misclassifications out of 20,000 test samples.

Table of Contents

Project Overview
Problem Statement
Dataset Description
Methodology
Feature Engineering
Model Results
SHAP Explainability
Dashboard Screenshots
How to Run
Tech Stack
Project Structure


Project Overview
This project delivers an AI-powered system that automatically classifies manufacturing production efficiency into three operational states. It integrates machine learning, feature engineering, class-imbalance handling, and explainable AI (XAI) so that operators can identify efficiency degradation — and understand why it is happening — before it translates into production losses.
A Random Forest classifier was selected as the final deployment model after comparison against Logistic Regression and XGBoost. SHAP (SHapley Additive exPlanations) turns each prediction into a transparent, actionable explanation, surfaced through an interactive Streamlit dashboard.
Problem Statement
Manufacturing facilities generate large volumes of sensor, machine, production, and network data. Traditional monitoring requires operators to manually interpret many metrics at once, which delays the response to efficiency degradation. Key challenges this project addresses:

Delayed detection of efficiency deterioration
Manual interpretation of complex operational metrics
Lack of automated efficiency classification
Limited visibility into the root causes of inefficiency
Increased production losses and operational downtime

Dataset Description
The dataset combines metrics across six operational domains, with efficiency status as the prediction target.
Feature CategoryVariablesSensor MetricsTemperature, VibrationProduction MetricsProduction Speed, Error RateEnergy MetricsPower ConsumptionQuality MetricsDefect RateMaintenance MetricsPredictive Maintenance ScoreNetwork MetricsLatency, Packet LossTargetEfficiency Status (High / Medium / Low)
The target is severely imbalanced: roughly 77.8% Low, 19.2% Medium, and 2.9% High efficiency.
Methodology
End-to-end pipeline, from raw data ingestion through explainable model deployment:
<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline architecture" width="320">
</p>
Data preprocessing steps:

Parsed Date and Timestamp into a unified datetime index
Sorted records chronologically
One-hot encoded Operation_Mode
Performed a stratified 80/20 train-test split
Applied RobustScaler to sensor variables
Applied SMOTE only on the training data
Preserved the original test distribution for evaluation

Data Leakage Prevention
The dataset was split into training and testing subsets before any resampling. SMOTE oversampling was applied exclusively to the training data, while the test set remained untouched and preserved the original class distribution. This prevents synthetic samples from influencing evaluation metrics and yields a realistic estimate of deployment performance.
Feature Engineering
Six engineered features capture stability, efficiency, and reliability signals that raw measurements alone do not express.
FeaturePurposeTemp_StabilityMachine thermal consistencyVibration_StabilityMechanical stabilityEnergy_Efficiency_RatioOutput per energy consumedError_Output_RatioError relative to throughputNetwork_ReliabilityUnified 6G quality indicatorMachine_Health_ScoreOverall operational health
Model Results
Three classifiers were trained on the SMOTE-balanced training set and evaluated on the untouched test set.
ModelAccuracyMacro F1Logistic Regression90.46%83.97%Random Forest99.97%99.80%XGBoost99.82%99.64%
<p align="center">
  <img src="assets/model_comparison.png" alt="Model comparison by macro F1" width="560">
</p>
Confusion matrix (Random Forest, n = 20,000 test samples): only 7 misclassifications — 6 High predicted as Medium, and 1 Medium predicted as Low.
<p align="center">
  <img src="assets/confusion_matrix.png" alt="Random Forest confusion matrix" width="460">
</p>
The strong separability is driven primarily by production-quality and throughput signals. Validation on external manufacturing datasets is recommended to confirm the result generalizes beyond this data.
SHAP Explainability
Feature importance and SHAP analysis both identify Error Rate, Production Speed, and Error Output Ratio as the dominant drivers — together accounting for over 90% of model importance.
<p align="center">
  <img src="assets/feature_importance.png" alt="Top 15 feature importances" width="560">
</p>
Global SHAP contributions, split by efficiency class:
<p align="center">
  <img src="assets/shap_summary.png" alt="Global SHAP contributions by class" width="380">
</p>
Per-prediction explanations make every classification auditable:
<p align="center">
  <img src="assets/shap_waterfall.png" alt="SHAP waterfall for a single prediction" width="560">
</p>
<p align="center">
  <img src="assets/shap_interaction.png" alt="SHAP interaction values" width="480">
</p>
Operator Recommendations
Because each prediction is explainable, SHAP contributions translate into concrete guidance, for example:

Machine 15 classified as Low Efficiency because:

Error Rate exceeded normal range
Production Speed decreased
Network Reliability deteriorated

Recommended Action: Inspect machine calibration and investigate network packet loss.

Dashboard Screenshots
An interactive Streamlit dashboard surfaces predictions and SHAP explanations for operators.
<!-- Add your dashboard screenshots to the assets/ folder and update the paths below -->
<p align="center">
  <img src="assets/dashboard_overview.png" alt="Dashboard overview" width="700">
</p>
<p align="center">
  <img src="assets/dashboard_explanation.png" alt="Per-prediction explanation view" width="700">
</p>

Place your screenshots (dashboard_overview.png, dashboard_explanation.png) in the assets/ folder.

How to Run
bash# 1. (Optional) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run app.py
Tech Stack
Python · Pandas · NumPy · scikit-learn · XGBoost · SHAP · imbalanced-learn (SMOTE) · Matplotlib · Seaborn · Streamlit
Project Structure
.
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── data/                   # Raw and processed datasets
├── src/                    # Preprocessing, feature engineering, training, SHAP
├── models/                 # Saved model artifacts
├── assets/                 # Figures and dashboard screenshots
└── README.md

Future Enhancements

Real-time streaming analytics
Predictive maintenance forecasting
Deep learning sequence models (LSTM / Transformer)
Edge AI deployment
Digital Twin integration
Reinforcement learning for autonomous optimization