from config import Config
import fasttext
config=Config()
model=fasttext.load_model(config.save_model+'model.bin')

result4 = model.test(config.processed_train_str)
print(result4)