from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from config import Config
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,classification_report
import pickle
conf=Config()
data=pd.read_csv(conf.processed_train_data,sep=',')
with open(conf.stopwords,'r',encoding='utf-8') as f:
    stopwords=f.read().split()#这样会把空格和换行符都识别到
tfidf=TfidfVectorizer(stop_words=stopwords)
features=tfidf.fit_transform(data['words'])[:10000]
print(features.shape)
#数据预处理
labels = data['label'][:10000]
x_train,x_text,y_train,y_text=train_test_split(features,labels,test_size=0.2,random_state=5)
#模型训练
model=RandomForestClassifier()
model.fit(x_train,y_train)
y_pred=model.predict(x_text)
#评估
print(f'准确率{accuracy_score(y_pred,y_text)*100}%')
print(f'召回率{recall_score(y_pred,y_text,average="micro")*100}%')
#保存模型
with open(conf.save_model,'wb') as f:
    pickle.dump(model,f)
    print(f"模型保存成功~")

with open(conf.save_tfidf,'wb') as f:
    pickle.dump(tfidf,f)
    print(f"词向量化器保存成功~")


