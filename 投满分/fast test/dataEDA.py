from config import Config
import pandas as pd
import jieba
conf=Config()
def pre_process(is_str=True):
    if is_str:
        p_dict={conf.train_data:conf.processed_train_str,
                conf.dev_data:conf.processed_dev_str,
                conf.test_data:conf.processed_test_str}
    else:
        p_dict={conf.train_data:conf.processed_train_word,
                conf.dev_data:conf.processed_dev_word,
                conf.test_data:conf.processed_test_word}
    for k,v in p_dict.items():
        data=pd.read_csv(k,names=['f','label'],sep='\t')
        if is_str:
            word=[' '.join(list(i)) for i in data['f']]
        else:
            word=[' '.join(jieba.lcut(i)) for i in data['f']]
        with open(conf.class_data,'r') as f:
            class_list = f.read().split()
        labels = ['__label__' + class_list[title] for title in data['label']]
        # print(labels[:5])
        lines = list(zip(labels, word))  # [('__label__education', '词 汇 阅 读 是 关 键   0 8 年 考 研 暑 期 英 语 复 习 全 指 南')]
        print(list(lines)[:5])
        # TODO:4.生成对应的训练文件
        with open(v, 'w', encoding='utf-8') as f:
            for line in lines:
                f.write(line[0] + ' ' + line[1] + '\n')
if __name__ == '__main__':
    pre_process()
    pre_process(is_str=False)