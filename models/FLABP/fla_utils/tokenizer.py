import hashlib
import json
import os
from collections import Counter


class BPETokenizer:
    def __init__(
        self,
        char_bag,
        max_len,
        target_vocab_size=512,
        pad_token="<PAD>",
        bos_token="<BOS>",
        eos_token="<EOS>",
    ):
        self.char_bag = list(char_bag)
        self.max_len = int(max_len)
        self.target_vocab_size = int(target_vocab_size)
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        self.special_tokens = [pad_token, bos_token, eos_token]
        self.merges = []  # list of (tok_a, tok_b)
        self._merge_rank = {}  # (tok_a, tok_b) -> priority index
        self._seq_cache = {}  # tuple(filtered_chars) -> tuple(token_ids)

        self.token_to_id = {}
        self.id_to_token = {}
        self._init_base_vocab()

    def _init_base_vocab(self):
        self.token_to_id = {}
        idx = 0
        for tok in self.special_tokens:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = idx
                idx += 1
        for ch in sorted(set(self.char_bag)):
            if ch not in self.token_to_id:
                self.token_to_id[ch] = idx
                idx += 1
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    def _rebuild_lookups(self):
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self._merge_rank = {pair: i for i, pair in enumerate(self.merges)}
        self._seq_cache.clear()

    @property
    def pad_id(self):
        return self.token_to_id[self.pad_token]

    @property
    def bos_id(self):
        return self.token_to_id[self.bos_token]

    @property
    def eos_id(self):
        return self.token_to_id[self.eos_token]

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    def to_state_dict(self):
        return {
            "char_bag": self.char_bag,
            "max_len": self.max_len,
            "target_vocab_size": self.target_vocab_size,
            "pad_token": self.pad_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "merges": [list(pair) for pair in self.merges],
            "token_to_id": dict(self.token_to_id),
        }

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(
            char_bag=state["char_bag"],
            max_len=state["max_len"],
            target_vocab_size=state["target_vocab_size"],
            pad_token=state["pad_token"],
            bos_token=state["bos_token"],
            eos_token=state["eos_token"],
        )
        obj.merges = [tuple(pair) for pair in state["merges"]]
        obj.token_to_id = dict(state["token_to_id"])
        obj._rebuild_lookups()
        return obj

    def save_cache(self, cache_path):
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.to_state_dict(), f, ensure_ascii=False)
        os.replace(tmp_path, cache_path)

    @classmethod
    def load_cache(cls, cache_path):
        if not os.path.exists(cache_path):
            return None
        with open(cache_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        return cls.from_state_dict(state)

    @staticmethod
    def compute_cache_key(
        train_passwords,
        max_len,
        char_bag,
        target_vocab_size,
        pad_token="<PAD>",
        bos_token="<BOS>",
        eos_token="<EOS>",
    ):
        # Hash password contents + order + tokenizer config so splits/configs never collide
        h = hashlib.sha256()
        meta = {
            "max_len": int(max_len),
            "target_vocab_size": int(target_vocab_size),
            "pad_token": pad_token,
            "bos_token": bos_token,
            "eos_token": eos_token,
            "char_bag": sorted(set(char_bag)),
            "n_passwords": len(train_passwords),
        }
        h.update(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        for pwd in train_passwords:
            h.update(pwd.encode("utf-8", errors="surrogatepass"))
            h.update(b"\n")
        return h.hexdigest()

    @staticmethod
    def _get_pair_counts(word_freqs):
        pair_counts = Counter()
        for symbols, freq in word_freqs.items():
            if len(symbols) < 2:
                continue
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq
        return pair_counts

    @staticmethod
    def _merge_pair_in_seq(symbols, best_pair):
        a, b = best_pair
        merged_tok = a + b
        out = []
        i = 0
        n = len(symbols)
        while i < n:
            if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                out.append(merged_tok)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)

    def fit(self, train_passwords, cache_dir=None, cache_key=None):
        cache_path = None
        if cache_dir and cache_key:
            cache_path = os.path.join(cache_dir, f"bpe_{cache_key}.json")
            cached = self.load_cache(cache_path)
            if cached is not None:
                self.char_bag = cached.char_bag
                self.max_len = cached.max_len
                self.target_vocab_size = cached.target_vocab_size
                self.pad_token = cached.pad_token
                self.bos_token = cached.bos_token
                self.eos_token = cached.eos_token
                self.merges = cached.merges
                self.token_to_id = cached.token_to_id
                self._rebuild_lookups()
                return self

        self._init_base_vocab()
        self.merges = []
        allowed = set(self.char_bag)

        word_freqs = Counter()
        for pwd in train_passwords:
            filtered = tuple(c for c in pwd if c in allowed)
            if filtered:
                word_freqs[filtered] += 1

        while len(self.token_to_id) < self.target_vocab_size:
            pair_counts = self._get_pair_counts(word_freqs)
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            merged_tok = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            if merged_tok not in self.token_to_id:
                self.token_to_id[merged_tok] = len(self.token_to_id)

            updated_freqs = Counter()
            for seq, freq in word_freqs.items():
                updated_freqs[self._merge_pair_in_seq(seq, best_pair)] += freq
            word_freqs = updated_freqs

        self._rebuild_lookups()

        if cache_path is not None:
            self.save_cache(cache_path)

        return self

    def tokenize_password(self, password):
        allowed = set(self.char_bag)
        filtered = tuple(c for c in password if c in allowed)
        cached_ids = self._seq_cache.get(filtered)
        if cached_ids is not None:
            return list(cached_ids)

        symbols = list(filtered)
        if self._merge_rank and len(symbols) >= 2:
            while len(symbols) >= 2:
                # Find highest-priority (lowest rank) adjacent pair present in symbols
                best_pos = -1
                best_rank = None
                for i in range(len(symbols) - 1):
                    rank = self._merge_rank.get((symbols[i], symbols[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pos = i
                if best_pos == -1:
                    break
                symbols[best_pos : best_pos + 2] = [
                    symbols[best_pos] + symbols[best_pos + 1]
                ]

        ids = [self.token_to_id[tok] for tok in symbols if tok in self.token_to_id]
        self._seq_cache[filtered] = tuple(ids)
        return ids

    def encode_password(self, password):
        subword_ids = self.tokenize_password(password)
        return [self.bos_id] + subword_ids + [self.eos_id]

    def decode_ids(self, token_ids, strip_special=True):
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        chars = []
        for tid in token_ids:
            if strip_special and tid in special_ids:
                continue
            tok = self.id_to_token.get(tid)
            if tok is not None:
                chars.append(tok)
        return "".join(chars)