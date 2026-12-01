import jieba
import pickle
from config import Config

conf=Config()
def pre_process(data):
    w=data['text']
    words=' '.join(jieba.lcut(w))
    with open(conf.save_tfidf,'rb') as f:
        tfidf=pickle.load(f)
    with open(conf.save_model,'rb') as f:
        model=pickle.load(f)
    #先用tfidf把words转成向量
    feature = tfidf.transform([words])
    pre=model.predict(feature)
    with open(conf.class_data,'rb') as f:
       class_word=f.read().split()
    return class_word[pre[0]]
if __name__=='__main__':
    data={'text':'教育 历史'}
    y=pre_process(data)
    print(y)