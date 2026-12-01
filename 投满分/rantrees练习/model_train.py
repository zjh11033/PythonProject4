from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from config import Config
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,classification_report
import pickle
conf=Config()
data=pd.read_csv(conf.processed_dev_data,sep='\t',names=['f','label'])
with open(conf.stopwords,'rb') as f:
    stopwords=f.read().split()
tfidf=TfidfVectorizer(stop_words=stopwords)
f=tfidf.fit_transform(data['f'])
labels=data['label']
x_train,x_text,y_train,y_text=train_test_split(f,labels,random_state=5)
model=RandomForestClassifier(n_estimators=100,random_state=5)
model=model.fit(x_train,y_train)
y_pre=model.predict(x_text)
print(accuracy_score(y_text,y_pre))
with open(conf.save_model,'wb') as f:
    model=pickle.dump(model,f)
with open(conf.save_tfidf,'wb') as f:
    tfidf=pickle.dump(tfidf,f)
