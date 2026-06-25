# oasisinfobyte-intenship-project4
# Twitter Sentiment Analysis using Machine Learning

##  Project Overview

This project performs Sentiment Analysis on Twitter data using Natural Language Processing (NLP) and Machine Learning techniques. The model classifies tweets into different sentiment categories based on their textual content.

## Dataset

Dataset Used: Twitter_Data.csv

The dataset contains:
- Cleaned tweet text
- Sentiment category labels
- Social media text data for sentiment classification

##  Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- TF-IDF Vectorization
- Naive Bayes Classification

##  Project Workflow

### 1. Data Loading
- Imported Twitter dataset
- Checked dataset shape and missing values

### 2. Data Cleaning
- Removed missing values
- Removed duplicate records
- Saved cleaned dataset

### 3. Data Visualization
- Created sentiment distribution bar chart
- Visualized sentiment categories

### 4. Feature Engineering
- Converted text into numerical features using TF-IDF Vectorizer
- Removed English stop words

### 5. Data Splitting
- Split dataset into training and testing sets
- 80% Training Data
- 20% Testing Data

### 6. Model Training
- Applied Multinomial Naive Bayes Algorithm
- Trained sentiment classification model

### 7. Model Evaluation
- Calculated Accuracy Score
- Generated Classification Report
- Evaluated model performance

### 8. Result Export
Generated output files:
- cleaned_twitter_data.csv
- sentiment_distribution.png
- model_results.txt

##  Output Files

### 1. Cleaned Dataset
Contains processed Twitter data without missing values and duplicates.

### 2. Sentiment Distribution Chart
Visual representation of sentiment categories.

### 3. Model Results
Contains:
- Accuracy Score
- Precision
- Recall
- F1-Score

