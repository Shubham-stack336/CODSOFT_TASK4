# Spam SMS Detection (CodSoft ML Internship - Task 4)

A machine learning model that classifies SMS messages as spam or ham (legitimate).

## Dataset
[SMS Spam Collection (Kaggle)](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset): 5,572 messages (4,825 ham, 747 spam)

## Approach
- Text to numbers using TF-IDF
- 80/20 stratified train-test split
- Compared models using 5-fold cross-validation (F1 score)

| Model | CV F1 |
|---|---|
| Naive Bayes | 0.86 |
| Logistic Regression | 0.93 |
| Linear SVM | **0.94** |

## Final Results (Linear SVM, test set)
- Accuracy: 98%
- Spam precision: 0.98
- Spam recall: 0.91
- Spam F1: 0.94

## How to Run
```
pip install pandas scikit-learn
python main.py
```
