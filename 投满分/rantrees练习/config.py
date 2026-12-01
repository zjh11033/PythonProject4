class Config():
    def __init__(self):
        self.train_data = '../01-data/train.txt'
        self.test_data = '../01-data/test.txt'
        self.dev_data = '../01-data/dev.txt'
        self.processed_train_data = './data/processed_train.csv'
        self.processed_test_data = './data/processed_test.csv'
        self.processed_dev_data = './data/processed_dev.csv'
        self.stopwords = '../01-data/stopwords.txt'
        self.save_model = './models/rf_model.pkl'
        self.save_tfidf = './models/rf_tfidf.pkl'
        self.class_data = '../01-data/class.txt'