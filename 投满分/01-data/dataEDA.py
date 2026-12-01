import pandas as pd
from config import Config
config = Config()
#读取多少数据
def read_data():
    data = pd.read_csv(config.train_data,sep='\t',names=['target','label'])
    print(len(data))
def get_label_count():
    data = pd.read_csv(config.train_data,sep='\t',names=['target', 'label'])
    label_dict={}
    for i in data['label']:
        if i not in label_dict:
            label_dict[i]=1
        else:
            label_dict[i]+=1
    print(f'每个分类多少个:')
    for k,v in label_dict.items():
        print(f'{k}类，有{v}个，占比为：{v/len(data):.2%}')
def data_count():
    data = pd.read_csv(config.train_data,sep='\t',names=['target','label'])
    data['target_len']=data['target'].str.len()
    print(f"""
            最长句子长度是{data['target_len'].max()}
            最短句子长度是{data['target_len'].min()}
            平均句子长度是{data['target_len'].mean()}
            句子长度的标准差是{data['target_len'].std()}
        """)

if __name__ == '__main__':
    data_count()
