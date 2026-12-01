import pandas as pd
from config import Config
import jieba
conf=Config()
f_dict={conf.train_data:conf.processed_train_data,
        conf.test_data:conf.processed_test_data,
        conf.dev_data:conf.processed_dev_data,}
for k,v in f_dict.items():
    data=pd.read_csv(k,sep='\t',names=['f','label'])
    data['words']=[' '.join(jieba.lcut(i)) for i in data['f']]
    data.to_csv(v,sep='\t',index=False)
