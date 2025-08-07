
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# # from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score

# import streamlit as st




# # Train_Test_Split for splitting the Dataset
# from sklearn.model_selection import train_test_split


# # Accuracy Score and Confusion Matrix is for Analysis of Models
# from sklearn.metrics import confusion_matrix
# from sklearn.metrics import accuracy_score

# #loading data
# data=pd.read_csv("D:\downloads\spam.csv")
# print(data)

# print(data.isnull().sum())
# data.drop_duplicates(inplace=True)

# mail_data=data.where((pd.notnull(data)),'')

# #label spam mail as 0 and ham as 1
# mail_data.loc[mail_data['Category']=='spam','Category',]=0
# mail_data.loc[mail_data['Category']=='ham','Category',]=1

# #separating data as text and label
# X=mail_data['Message']
# Y=mail_data['Category']

# print(X)

# print(Y)

# X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=3)

# print(X.shape)
# print(X_train.shape)
# print(X_test.shape)

# #feature extraction- transform data to feature vectors
# feature_extraction=TfidfVectorizer(min_df=1,stop_words='english',lowercase=True)
# X_train_features=feature_extraction.fit_transform(X_train)
# X_test_features=feature_extraction.transform(X_test)


# #convert Y_train and Y_test values as integers

# Y_train=Y_train.astype('int')
# Y_test=Y_test.astype('int')

# print(X_train_features)

# # Model 1 -  
# model1= LogisticRegression()
# model1.fit(X_train_features, Y_train)
# #prediction on training data
# prediction_on_training_data=model1.predict(X_train_features)
# accuracy_on_training_data=accuracy_score(Y_train,prediction_on_training_data)

# print('accuracy on training data',accuracy_on_training_data)

# prediction_on_test_data=model1.predict(X_test_features)
# accuracy_on_test_data=accuracy_score(Y_test,prediction_on_test_data)

# print('accuracy on test data',accuracy_on_test_data)

# from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# report1 = classification_report(Y_test, prediction_on_test_data)
# print(report1)



# # Assuming feature_extraction and model1 are already defined and loaded

# def predict(Message):
#     input_data_features = feature_extraction.transform([Message])
#     prediction = model1.predict(input_data_features)
#     return prediction[0]  # Return a single value (0 or 1)

# st.header('Spam Detection')
# user_input = st.text_input('Enter message here')

# if st.button('Validate'):
#     output = predict(user_input)
    
#     if output == 1:
#         st.success(" This is a **ham** (not spam) message.")
#     else:
#         st.error(" This is a **spam** message.")




# input_mail="Even my brother is not like to speak with me. They treat me like aids patent."
 # convert data into feature vector
# input_data_features=feature_extraction.transform([input_message])
# prediction=model1.predict(input_data_features)
 # print(prediction)

# if(prediction[0]==1):
#   print('ham mail')
# else:
#   print('spam mail')
import pandas as pd
import re
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

#  Data Loading 
data = pd.read_csv("D:\downloads\spam.csv", encoding='latin-1')[['Category', 'Message']]
print(data)
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].str.strip().str.lower().map({'spam': 0, 'ham': 1})

# Text Cleaning 
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

data['cleaned'] = data['Message'].apply(clean_text)

# Splitting 
X = data['cleaned']
Y = data['Category']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=42)

#  Feature Extraction 
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

#  Oversample Minority Class 
sm = SMOTE(random_state=42)
X_train_features, Y_train = sm.fit_resample(X_train_features, Y_train)

#  Train Models 
models = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": LinearSVC()
}

for name, model in models.items():
    model.fit(X_train_features, Y_train)
    preds = model.predict(X_test_features)
    print(f"--- {name} ---")
    print("Accuracy:", accuracy_score(Y_test, preds))

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

for name, model in models.items():
    model.fit(X_train_features, Y_train)
    preds = model.predict(X_test_features)

    print(f"\n--- {name} ---")
    print("Accuracy:", accuracy_score(Y_test, preds))
    print("Confusion Matrix:\n", confusion_matrix(Y_test, preds))
    print("Classification Report:\n", classification_report(Y_test, preds))


#  Choose Best Model
final_model = models["Logistic Regression"]

#  Prediction Function 
def predict_message(msg):
    msg_clean = clean_text(msg)
    features = vectorizer.transform([msg_clean])
    prediction = final_model.predict(features)
    return "Ham" if prediction[0] == 1 else "Spam"
test_msg = "congratulations u won a lottery"
print("Prediction for test message:", predict_message(test_msg))


#  Streamlit Interface 
st.title(" Spam Detection")


user_input = st.text_input(" Enter your message here:")

if st.button("Check"):
    result = predict_message(user_input)
    if result == "Ham":
        st.success("This is a 'Ham' (not spam) message.")
    else:
        st.error(" This is a 'Spam' message.")
