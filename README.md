# Smart Clothing Fit Assistant 👗

A machine learning-powered web application that helps users estimate how well a clothing size may fit them.

**Live Demo:** 
[Try Smart Clothing Fit Assistant](https://smart-clothing-fit-assistant.streamlit.app/)

## Features
- Select a garment from the available catalogue.
- Enter personal measurements and body details.
- Check the predicted fit of a selected size.
- Compare predicted fit probabilities across available sizes.
- Get a recommended size based on model predictions.

## Machine Learning
- CatBoost Classifier
- Multi-class classification: Fit, Small, Large
- Feature preprocessing using ColumnTransformer
- Model evaluation using accuracy, balanced accuracy and classification report.

## Tech Stack
- Python
- Pandas
- Scikit-learn
- CatBoost
- Streamlit
- Joblib

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run app.py

## Note
Predictions are estimates based on the training dataset and are not guaranteed real-world fit outcomes.
