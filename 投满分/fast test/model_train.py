import fasttext
from config import Config
conf=Config()
model1 = fasttext.train_supervised(conf.processed_train_str,autotuneValidationFile=conf.processed_test_str,autotuneDuration=500,thread=9)
pre=model1.text(conf.processed_dev_str)
model1.save_model(conf.save_model+'model1.bin')
#保存模型

#model2 = fasttext.train_supervised(conf.processed_train_word,autotuneValidationFile=conf.processed_test_word,autotuneDuration=400,thread=8)
#￥model2.save_model(conf.save_model + 'model2.bin')
print(pre)

