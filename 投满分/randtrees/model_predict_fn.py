import jieba
from config import Config
import pickle
conf=Config()
def model_predict(data):
    word=' '.join(jieba.cut(data))
    with open(conf.save_model,'rb') as f:
        model=pickle.load(f)
    with open(conf.save_tfidf,'rb') as f:
        tfidf=pickle.load(f)
    feature=tfidf.transform([word])
    pre=model.predict(feature)
    with open(conf.class_data,'rb') as f:
        class_data=f.read().split()
    return class_data[pre[0]]
print(model_predict('今天天气 666'))


