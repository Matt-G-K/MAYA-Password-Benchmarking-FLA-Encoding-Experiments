import numpy as np

from models.FLAUS.fla_utils.tokenizer import Tokenizer

class DataLoader:
    def __init__(self, train_passwords, test_passwords, max_length, params):
        self.PASSWORD_END = "\n"
        self.max_length = max_length

        data_cfg = params.get("data", {})
        self.char_bag = data_cfg["char_bag"]
        subword_vocab_size = data_cfg.get("subword_vocab_size", 1024)
        max_subword_len = data_cfg.get("max_subword_len", 6)

        self.tokenizer = Tokenizer(
            chars=self.char_bag,
            maxlen=self.max_length,
            PASSWORD_END=self.PASSWORD_END,
            padding_character=False,
            subword_vocab_size=subword_vocab_size,
            max_subword_len=max_subword_len,
        )

        self.train_passwords = train_passwords
        self.test_passwords = set(test_passwords)

        # Learn unigram subword vocabulary from training passwords
        self.tokenizer.fit_subwords(self.train_passwords)

    def prepare_y_data(self, y_tok_list):
        y_vec = np.zeros(
            (len(y_tok_list), self.tokenizer.vocab_size), dtype=np.float32
        )
        self.tokenizer.y_encode_into(y_vec, y_tok_list)
        return y_vec

    def prepare_x_data(self, x_strs):
        return self.tokenizer.encode_many(x_strs)

    def prepare_data(self, data):
        x_str = [""]
        y_tok_list = []

        for password in data:
            subwords = self.tokenizer.tokenize(password)
            current_prefix = ""
            for tok in subwords:
                current_prefix += tok
                x_str.append(current_prefix)
                y_tok_list.append(tok)
            x_str.append("")
            y_tok_list.append(self.PASSWORD_END)

        x_vec = self.prepare_x_data(x_str[:-1])
        y_vec = self.prepare_y_data(y_tok_list)
        return x_vec, y_vec

    def get_batches(self, batch_size=128, is_train=True):
        data = self.train_passwords if is_train else list(self.test_passwords)

        for i in range(0, len(data) - batch_size + 1, batch_size):
            batch = [pwd for pwd in data[i : i + batch_size]]
            x_vec, y_vec = self.prepare_data(batch)
            yield x_vec, y_vec

    def get_test_size(self):
        return len(self.test_passwords)

    def get_train_size(self):
        return len(self.train_passwords)

    def encode_password(self, password):
        return self.tokenizer.encode(password, maxlen=self.max_length)

    def remove_padding(self, password):

        return password

    def decode_password(self, password):

        return password
    