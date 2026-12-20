# Versora AI – Naive Bayes Intent Classification

Versora AI is a chatbot interface that identifies the intent behind a user's message. It uses **Multinomial Naive Bayes** with **TF-IDF (Term Frequency–Inverse Document Frequency)** to classify incoming text into one of 30 predefined intents.

## Project overview

The goal of this project is to demonstrate how a traditional machine-learning model can understand the purpose of a text message and route it to the appropriate intent.

### Model and approach

- **Algorithm:** Multinomial Naive Bayes
- **Text representation:** TF-IDF
- **Task:** Multi-class text / intent classification
- **Number of intents:** 30
- **Dataset size:** 1,244 examples
- **Data sources:** Hugging Face data and synthetically created examples
- **Preprocessing:** Duplicate examples were removed.
- **Evaluation split:** 80% training data and 20% testing data, using stratification.

### Reported evaluation results

| Metric | Result |
|---|---:|
| Accuracy | 65.86% |
| Macro precision | 0.71 |
| Macro recall | 0.65 |
| Macro F1-score | 0.66 |

These are the results reported for the project's evaluation run. Performance may vary if the dataset, preprocessing, or train/test split changes.

## Project files

The Streamlit demo folder contains:

```text
Versora_Naive_Bayes_Demo/
├── app.py
├── versora_naive_bayes_model.pkl
└── versora_tfidf_vectorizer.pkl
```

- `app.py` – Streamlit application that accepts a message and displays the predicted intent.
- `versora_naive_bayes_model.pkl` – Saved trained Multinomial Naive Bayes model.
- `versora_tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer used to convert text into model features.

The training dataset used in the notebook is named `versora_chatbot_dataset.csv`. The CSV and training notebook are separate from the three-file demo folder shown above unless you add them to the repository.

## Installation

1. Make sure Python is installed.
2. Download or clone this repository.
3. Open a terminal in the `Versora_Naive_Bayes_Demo` folder.
4. Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the application

Start the Streamlit app from the project folder:

```bash
python -m streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the demo.

## How it works

1. The user enters a message in the Streamlit interface.
2. The saved TF-IDF vectorizer transforms the message into numerical features.
3. The trained Multinomial Naive Bayes model predicts the most likely intent.
4. The application displays the predicted intent.

## Technologies used

- Python
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Notes
The saved model and vectorizer files must be present in the same folder as `app.py` for the demo to load successfully. The model is intended for the project's 30 supported intents; it is not a general-purpose conversational AI model.

