class Config():
    def __init__(self):
        self.train_data = '../01-data/train.txt'
        self.test_data = '../01-data/test.txt'
        self.dev_data = '../01-data/dev.txt'
        self.processed_train_str = './data/processed_train_str.csv'
        self.processed_test_str = './data/processed_test_str.csv'
        self.processed_dev_str = './data/processed_dev_str.csv'
        self.processed_train_word = './data/processed_train_word.csv'
        self.processed_test_word= './data/processed_test_word.csv'
        self.processed_dev_word = './data/processed_dev_word.csv'
        self.stopwords = '../01-data/stopwords.txt'
        self.save_model = './model/'
        self.class_data = '../01-data/class.txt'