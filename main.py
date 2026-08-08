from tkinter import *
from tkinter import filedialog
import tkinter
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import numpy as np
import pandas as pd

from nltk.corpus import stopwords
from string import punctuation

from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------------- NLTK ----------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------------- GUI ----------------
main = tkinter.Tk()
main.title("Sentiment Analysis of Customer Product Reviews Using Machine Learning")
main.geometry("1300x720")
main.config(bg="red")

font1 = ('times', 13, 'bold')

filename = ""
X_train = X_test = y_train = y_test = None
vector = None
classifier = None
accuracy_list = []

# ---------------- TEXT AREA ----------------
text = Text(main, height=25, width=90)
text.place(x=400, y=110)
text.config(font=font1)

# ---------------- CLEANING ----------------
def clean_doc(doc):
    tokens = doc.split()
    table = str.maketrans('', '', punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word.isalpha()]
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [word for word in tokens if len(word) > 2]
    return ' '.join(tokens)

# ---------------- UPLOAD ----------------
def upload():
    global filename
    filename = filedialog.askopenfilename()
    text.delete('1.0', END)
    text.insert(END, "Dataset Loaded:\n" + filename + "\n")

# ---------------- PREPROCESS ----------------
def preprocess():
    global X_train, X_test, y_train, y_test, vector

    if filename == "":
        text.insert(END, "Please upload dataset first!\n")
        return

    text.delete('1.0', END)

    data = pd.read_csv(filename, encoding="ISO-8859-1")

    X = []
    Y = []

    for i in range(len(data)):
        sentiment = data.iloc[i, 0]
        review = str(data.iloc[i, 1])

        # Binary labels
        if sentiment >= 4:
            label = 1
        elif sentiment <= 2:
            label = 0
        else:
            continue

        review = clean_doc(review.lower())

        if review != "":
            X.append(review)
            Y.append(label)

    Y = np.array(Y)

    vector = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1,2),
        max_features=5000,
        min_df=5,
        max_df=0.8
    )

    X = vector.fit_transform(X)

    # ----- TF-IDF TABLE OUTPUT -----
    feature_names = vector.get_feature_names_out()
    tfidf_df = pd.DataFrame(X.toarray(), columns=feature_names)

    text.insert(END, str(tfidf_df.head(20)) + "\n\n")
    text.insert(END, f"[{tfidf_df.shape[0]} rows x {tfidf_df.shape[1]} columns]\n")
    text.insert(END, "Total reviews found in dataset : " + str(tfidf_df.shape[0]) + "\n")
    text.insert(END, "Total words found in dataset : " + str(tfidf_df.shape[1]) + "\n\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    text.insert(END, "Preprocessing Completed Successfully!\n")

# ---------------- EVALUATE MODEL ----------------
def evaluate_model(model, name):
    global classifier, accuracy_list
    text.delete('1.0', END)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions) * 100
    precision = precision_score(y_test, predictions) * 100
    recall = recall_score(y_test, predictions) * 100
    f1 = f1_score(y_test, predictions) * 100

    text.insert(END, f"===== {name} Results =====\n")
    text.insert(END, f"Accuracy  : {round(acc,2)}%\n")
    text.insert(END, f"Precision : {round(precision,2)}%\n")
    text.insert(END, f"Recall    : {round(recall,2)}%\n")
    text.insert(END, f"F1 Score  : {round(f1,2)}%\n")

    classifier = model
    accuracy_list.append(acc)

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# ---------------- MODELS ----------------
def runSVM():
    if X_train is None:
        text.insert(END, "Preprocess first!\n")
        return
    model = LinearSVC(dual=False)
    evaluate_model(model, "Linear SVM")

def runNB():
    if X_train is None:
        text.insert(END, "Preprocess first!\n")
        return
    model = MultinomialNB()
    evaluate_model(model, "Multinomial Naive Bayes")

def runLR():
    if X_train is None:
        text.insert(END, "Preprocess first!\n")
        return
    model = LogisticRegression(max_iter=1000)
    evaluate_model(model, "Logistic Regression")

# ---------------- RUN ALL MODELS ----------------
def run_all_models():
    if X_train is None:
        text.insert(END, "Preprocess dataset first!\n")
        return

    text.delete('1.0', END)

    # SVM
    svm_model = LinearSVC(dual=False)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred) * 100

    # NB
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_pred = nb_model.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred) * 100

    # LR
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred) * 100

    text.insert(END, "SVM Accuracy : " + format(svm_acc, ".5f") + "\n")
    text.insert(END, "Naive Bayes Accuracy : " + format(nb_acc, ".5f") + "\n")
    text.insert(END, "Logistic Regression Accuracy : " + format(lr_acc, ".5f") + "\n")

# ---------------- PREDICTION ----------------
def predict_review():
    global classifier

    if classifier is None:
        text.insert(END, "Run a model first!\n")
        return

    testfile = filedialog.askopenfilename()
    testData = pd.read_csv(testfile, encoding="ISO-8859-1")

    text.delete('1.0', END)

    for i in range(len(testData)):
        review = str(testData.iloc[i, 0])
        review_clean = clean_doc(review.lower())
        vectorized = vector.transform([review_clean])
        prediction = classifier.predict(vectorized)

        sentiment = "Positive" if prediction[0] == 1 else "Negative"

        text.insert(END, "Review: " + review + "\n")
        text.insert(END, "Predicted Sentiment: " + sentiment + "\n\n")

# ---------------- ACCURACY GRAPH ----------------
def graph():
    if len(accuracy_list) == 0:
        text.insert(END, "Run models first!\n")
        return

    models = ["SVM", "Naive Bayes", "Logistic Regression"]
    plt.bar(models[:len(accuracy_list)], accuracy_list)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Accuracy Comparison")
    plt.show()

# ---------------- UI ----------------
Label(main, text="Sentiment Analysis of Customer Product Reviews Using Machine Learning",
      bg="#fff2a8", fg="purple", font=('times', 18, 'bold')).place(x=250, y=20)

Button(main, text="Upload Dataset", command=upload, font=font1).place(x=50, y=110)
Button(main, text="Preprocess Dataset", command=preprocess, font=font1).place(x=50, y=160)
Button(main, text="Run SVM Algorithm", command=runSVM, font=font1).place(x=50, y=210)
Button(main, text="Run Naive Bayes Algorithm", command=runNB, font=font1).place(x=50, y=260)
Button(main, text="Run Logistic Regression", command=runLR, font=font1).place(x=50, y=310)
Button(main, text="Run All Models", command=run_all_models, font=font1).place(x=50, y=360)
Button(main, text="Detect Sentiment ", command=predict_review, font=font1).place(x=50, y=410)
Button(main, text="Accuracy Graph", command=graph, font=font1).place(x=50, y=460)

main.mainloop()