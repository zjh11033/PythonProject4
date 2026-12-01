import pandas as pd
import jieba
from config import Config
cof=Config()
cof_dict={cof.train_data:cof.processed_train_data,
          cof.test_data:cof.processed_test_data,
          cof.dev_data:cof.processed_dev_data}
for k,v in cof_dict.items():
    data=pd.read_csv(k,sep='\t',names=['targe','label'])
    data['words']=[' '.join(jieba.lcut(a)) for a in data['targe']]
    #保存
    data.to_csv(v,index=False)
    #print(data)