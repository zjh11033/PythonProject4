import pandas as pd
import jieba
from config import Config
import fasttext
conf=Config()
model=fasttext.load_model(conf.save_model+'model.bin')
def pre_fn(data):
    word=' '.join(jieba.cut(data))
    l=model.predict(word)
    relus=l[0][0].replace('__label__','')
    return relus
