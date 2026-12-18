# SMS Spam Filter

A supervised machine learning model that classifies text messages as spam or not spam ("ham"). Built with Python and Scikit-learn.

## Results

Evaluated on a held-out test set of 1,034 messages (20% of the data, never used for training):

| Model | Accuracy | Spam precision | Spam recall |
|---|---|---|---|
| Multinomial Naive Bayes | **98.4%** | 97.5% | 89.3% |
| Logistic Regression | 97.4% | 90.6% | 88.6% |

Naive Bayes missed 14 of 131 spam messages and wrongly flagged 3 of 903 normal messages. Full output is in `results.txt`.

For context, only about 13% of the messages are spam, so a model that labels everything "ham" would already score about 87% accuracy. That is why the table also shows precision and recall for the spam class.

**Limitation.** I compared the two models on the test set and kept the better one, so the 98.4% is slightly optimistic. A stricter setup would use a separate validation set or cross-validation for model selection.

## How it works

1. Load the SMS Spam Collection and drop duplicate messages (so the same text can't appear in both train and test).
2. Split 80/20, stratified so both sets have the same spam rate.
3. Convert text to TF-IDF features (single words and word pairs, English stop words removed).
4. Train a classifier, compare two, and save the best.

## Run it

```bash
pip install -r requirements.txt
python spam_filter.py train
python spam_filter.py predict "WINNER! You have won a free prize, call now to claim"
```

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida & Hidalgo, UCI Machine Learning Repository), 5,574 messages before duplicate removal.
