# Tata-sense-Machine-Failure-Prediction
AI-powered machine failure prediction system for Tata Steel — built with Streamlit, Random Forest, and Gemini API for real-time predictive maintenance and natural language insights.

🏭 TataSense — Machine Failure Intelligence

An end-to-end predictive maintenance web application built on Tata Steel's 
sensor data. Uses a Random Forest classifier with custom-engineered features 
to predict machine failures before they happen, wrapped in an interactive 
Streamlit dashboard with Gemini AI-powered chat for natural language analysis.

🔧 Tech Stack
  • ML Model     — Random Forest with class_weight='balanced' for imbalance handling
  • Features     — Engineered Power (RPM × Torque) and Temp_Diff signals
  • Frontend     — Streamlit with Plotly interactive charts
  • AI Chat      — Google Gemini API for conversational model explainability
  • Evaluation   — ROC-AUC, Precision-Recall, Confusion Matrix, Feature Importance

📊 Key Results
  • ROC-AUC: 0.85+
  • Handles severe class imbalance (~11% failure rate)
  • Stratified 80/20 train-validation split

📱 App Features
  • Dashboard      — Live KPI cards + 4 EDA sensor charts
  • Model Analytics — ROC curve, PR curve, confusion matrix, feature importance
  • Live Prediction — Real-time failure risk gauge from manual sensor input
  • Gemini AI Chat  — Ask questions about the model in plain English
  • Prediction Log  — Session history with CSV export
