import hashlib
import os
import pickle
import numpy as np

from models.FLABP.fla_utils.tokenizer import BPETokenizer


class DataLoader:
    def __init__(
        self,
        train_passwords,
        test_passwords,
        max_length,
        params,
        cache_dir="cache/flabp",
        num_workers=4,
        chunk_size=250_000,
    ):
        self.max_length = int(max_length)
        self.max_token_len = self.max_length + 1
        data_cfg = params.get("data", {})
        model_cfg = params.get("model", {})

        self.char_bag = data_cfg["char_bag"]
        target_vocab_size = model_cfg.get("bpe_vocab_size", 512)
        self.cache_dir = cache_dir

        self.tokenizer = BPETokenizer(
            char_bag=self.char_bag,
            max_len=self.max_length,
            target_vocab_size=target_vocab_size,
        )

        self.train_passwords = list(train_passwords)
        self.test_passwords = list(test_passwords)

        tok_cache_key = BPETokenizer.compute_cache_key(
            train_passwords=self.train_passwords,
            max_len=self.max_length,
            char_bag=self.char_bag,
            target_vocab_size=target_vocab_size,
            pad_token=self.tokenizer.pad_token,
            bos_token=self.tokenizer.bos_token,
            eos_token=self.tokenizer.eos_token,
        )
        self.tokenizer.fit(
            self.train_passwords,
            cache_dir=self.cache_dir,
            cache_key=tok_cache_key,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

        # Cache pre-encoded training token sequences once per dataset/tokenizer config
        self._train_encoded_passwords = self._load_or_build_encoded_train(tok_cache_key)

    @property
    def vocab_size(self):
        return self.tokenizer.vocab_size

    def _encoded_train_cache_path(self, tok_cache_key):
        h = hashlib.sha256()
        h.update(tok_cache_key.encode("utf-8"))
        h.update(f"|n={len(self.train_passwords)}".encode("utf-8"))
        for pwd in self.train_passwords:
            h.update(pwd.encode("utf-8", errors="surrogatepass"))
            h.update(b"\n")
        return os.path.join(self.cache_dir, f"encoded_train_{h.hexdigest()}.pkl")

    def _load_or_build_encoded_train(self, tok_cache_key):
        os.makedirs(self.cache_dir, exist_ok=True)
        enc_path = self._encoded_train_cache_path(tok_cache_key)
        if os.path.exists(enc_path):
            with open(enc_path, "rb") as f:
                return pickle.load(f)

        print(f"[I] - Encoding {len(self.train_passwords)} training passwords into cache...")
        unique_pwds = list(dict.fromkeys(self.train_passwords))
        encoded_map = {pwd: self.tokenizer.encode_password(pwd) for pwd in unique_pwds}
        encoded = [encoded_map[pwd] for pwd in self.train_passwords]

        tmp_path = f"{enc_path}.tmp.{os.getpid()}"
        with open(tmp_path, "wb") as f:
            pickle.dump(encoded, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, enc_path)
        print(f"[I] - Saved encoded training cache to {enc_path}")
        return encoded

    def prepare_batch_from_encoded(self, encoded_batch):
        x_seqs = []
        y_seqs = []
        pad_id = self.tokenizer.pad_id

        for seq in encoded_batch:
            if len(seq) < 2:
                continue
            for end_idx in range(1, len(seq)):
                prefix = seq[:end_idx]
                target = seq[end_idx]
                if len(prefix) > self.max_length:
                    prefix = prefix[-self.max_length :]
                padded = prefix + [pad_id] * (self.max_length - len(prefix))
                x_seqs.append(padded)
                y_seqs.append(target)

        if not x_seqs:
            return np.empty((0, self.max_length), dtype=np.int64), np.empty(
                (0,), dtype=np.int64
            )
        return np.asarray(x_seqs, dtype=np.int64), np.asarray(y_seqs, dtype=np.int64)

    def get_batches(self, batch_size=128, is_train=True):
        if is_train:
            source = self._train_encoded_passwords
        else:
            source = [self.tokenizer.encode_password(pwd) for pwd in self.test_passwords]

        for i in range(0, len(source) - batch_size + 1, batch_size):
            batch = source[i : i + batch_size]
            x_vec, y_vec = self.prepare_batch_from_encoded(batch)
            yield x_vec, y_vec

    def get_train_size(self):
        return len(self.train_passwords)

    def get_test_size(self):
        return len(self.test_passwords)