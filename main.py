import pandas as pd

df = pd.read_csv("spam.csv",encoding="latin-1")

print(df.head())
print(df.shape)

df = df[["v1", "v2"]]
df.columns = ["label", "message"]

print(df.head())
print(df["label"].value_counts())

from sklearn.model_selection import train_test_split

df["label"] = df["label"].map({"ham": 0, "spam":1})

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)

print(len(X_train), len(X_test))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Training ho gayi!")


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(class_weight="balanced"),
    "SVM": LinearSVC(class_weight="balanced"),
}

for name, clf in models.items():
    pipe = make_pipeline(TfidfVectorizer(stop_words="english"), clf)
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")
    print(name, scores.mean())


final_model = make_pipeline(
    TfidfVectorizer(stop_words="english"),
    LinearSVC(class_weight="balanced")
)
final_model.fit(X_train, y_train)

final_pred = final_model.predict(X_test)
print("----- FINAL SVM MODEL -----")
print(confusion_matrix(y_test, final_pred))
print(classification_report(y_test, final_pred, target_names=["ham", "spam"]))

msg = input("Koi message likho: ")
result = final_model.predict([msg])[0]
print("SPAM" if result == 1 else "HAM (normal)")
