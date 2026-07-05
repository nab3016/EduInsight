# EduInsight

## AI and Machine Learning-Based Educational Decision Support System for Real-Time Student Performance Analysis

EduInsight is an MSc Data Science major project developed to demonstrate how Artificial Intelligence, Machine Learning, and Business Intelligence 2.0 concepts can support timely educational decision-making.

## Key Features

- Interactive executive analytics dashboard
- Machine learning-based student performance prediction
- Four performance categories: At Risk, Average, Good, and Excellent
- At-risk student identification
- Real-time decision-support recommendations
- Prediction confidence visualization
- Feature importance analysis
- Model evaluation reporting

## Machine Learning Model

The system uses a Random Forest Classifier to predict student performance categories from academic and engagement indicators.

### Input Features

- Attendance
- Assignment Score
- Quiz Score
- Previous Academic Score
- Study Hours
- Class Participation
- Internet Access
- Extracurricular Participation

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## Dataset Transparency

The project uses a synthetically generated dataset for academic prototype development and evaluation. No real student personally identifiable information is used.

## Project Structure

EduInsight contains the application source code, model training pipeline, dataset, trained model, evaluation results, and implementation screenshots.

## Installation

Install required dependencies using:

    pip install -r requirements.txt

## Train the Model

Run:

    python train_model.py

## Run the Application

Run:

    streamlit run app.py

## Responsible Use

EduInsight is an academic prototype. Machine learning predictions should support, rather than replace, professional educator judgment.

## Academic Context

MSc Data Science Final Major Project