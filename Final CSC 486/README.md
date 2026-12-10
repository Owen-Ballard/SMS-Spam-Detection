
# SMS Spam Detection Using Machine Learning

CSC 486 - Data Mining Final Project

## Project Overview

This project uses machine learning to classify SMS messages as spam or legitimate. I compared three models: Naive Bayes, Logistic Regression, and Support Vector Machine (SVM).

I also tested different TF-IDF features, tuned the models' hyperparameters, and adjusted SVM's decision threshold to see if I could improve spam detection.

## Dataset

Dataset: UCI SMS Spam Collection

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The original dataset contains 5,574 SMS messages. After cleaning and removing duplicates, 5,159 messages remained.

The data was split into 80% training and 20% testing using a stratified split.

## Methods

- Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)
- TF-IDF feature extraction
- Five-fold cross-validation
- Hyperparameter tuning with GridSearchCV
- SVM decision threshold adjustment

## Requirements

- Python 3.13
- Jupyter Notebook or VS Code with the Jupyter extension
- Libraries listed in `requirements.txt`

## How to Run

1. Download or extract the project folder.
2. Make sure `SMSSpamCollection` is inside the `data` folder.
3. Open the project folder in VS Code.
4. Create a Python virtual environment:

   python -m venv .venv

5. Install the required libraries:

   .venv\Scripts\python.exe -m pip install -r requirements.txt

6. Open `SMS_Spam_Detection.ipynb`.
7. Select the Python environment as the notebook kernel.
8. Run all cells from top to bottom.

The notebook loads the dataset, prepares the text, trains the models, runs the experiments, and displays the results.

## Results

The optimized SVM achieved a 95.51% spam F1-score using its default decision threshold.

Changing the threshold to -0.2 increased the F1-score to 95.62%. It detected three more spam messages but also produced three false positives.

## Reproducibility

The project uses `random_state=42` for reproducible data splitting and model evaluation where applicable.

The required package versions are listed in `requirements.txt`.
