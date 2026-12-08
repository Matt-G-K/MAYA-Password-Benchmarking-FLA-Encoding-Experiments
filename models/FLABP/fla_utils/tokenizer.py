from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
import numpy as np


def _count_password_chunk(args):
    """Top-level worker function required for Windows multiprocessing spawn."""
    chunk, allowed_list = args
    allowed = set(allowed_list)
    local_counts = Counter(chunk)
    filtered_freqs = Counter()
    for pwd, freq in local_counts.items():
        filtered = tuple(ch for ch in pwd if ch in allowed)
        if len(filtered) >= 2:
            filtered_freqs[filtered] += freq
    return filtered_freqs


def count_sequences_parallel(train_passwords, char_bag, num_workers=4, chunk_size=250_000):
    """Filter and count sequences across multiple processes."""
    if not train_passwords:
        return Counter()

    chunks = [
        (train_passwords[i : i + chunk_size], char_bag)
        for i in range(0, len(train_passwords), chunk_size)
    ]
    total_freqs = Counter()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for partial in executor.map(_count_password_chunk, chunks):
            total_freqs.update(partial)
    return total_freqs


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
        self.id_to_token = {i: t for i, t in self.token_to_id.items()}
        self._merge_rank = {pair: i for i, pair in enumerate(self.merges)}
        self._special_id_set = {
            tid for tid in (self.pad_id, self.bos_id, self.eos_id) if tid is not None
        }
        self._seq_cache.clear()
        self._decode_tuple_cached.cache_clear()

    @lru_cache(maxsize=262_144)
    def _decode_tuple_cached(self, token_tuple, strip_special=True):
        special_ids = self._special_id_set
        id_to_token = self.id_to_token
        chars = []
        for tid in token_tuple:
            if strip_special and tid in special_ids:
                continue
            tok = id_to_token.get(tid)
            if tok is not None:
                chars.append(tok)
        return "".join(chars)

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

    def fit(
        self,
        train_passwords,
        cache_dir=None,
        cache_key=None,
        num_workers=1,
        chunk_size=250_000,
    ):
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

        # Local integer vocab tables for fast inner-loop merging
        tok_to_id = dict(self.token_to_id)
        id_to_tok = {i: t for t, i in tok_to_id.items()}
        next_id = len(tok_to_id)

        allowed = set(self.char_bag)

        if num_workers and num_workers > 1 and len(train_passwords) >= chunk_size:
            filtered_char_freqs = count_sequences_parallel(
                train_passwords=train_passwords,
                char_bag=self.char_bag,
                num_workers=num_workers,
                chunk_size=chunk_size,
            )
            seq_freq_map = Counter()
            for filtered_chars, freq in filtered_char_freqs.items():
                ids = tuple(tok_to_id[c] for c in filtered_chars if c in tok_to_id)
                if len(ids) >= 2:
                    seq_freq_map[ids] += freq
        else:
            raw_counts = Counter(train_passwords)
            seq_freq_map = Counter()
            for pwd, freq in raw_counts.items():
                ids = tuple(tok_to_id[c] for c in pwd if c in allowed and c in tok_to_id)
                if len(ids) >= 2:
                    seq_freq_map[ids] += freq

        if not seq_freq_map:
            self.token_to_id = tok_to_id
            self._rebuild_lookups()
            if cache_path is not None:
                self.save_cache(cache_path)
            return self

        seqs = [list(seq) for seq in seq_freq_map.keys()]
        weights = list(seq_freq_map.values())

        pair_counts = Counter()
        pair_to_seqs = defaultdict(set)

        for seq_idx, seq in enumerate(seqs):
            w = weights[seq_idx]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += w
                pair_to_seqs[pair].add(seq_idx)

        def _remove_seq_pairs(seq_idx):
            seq = seqs[seq_idx]
            w = weights[seq_idx]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] -= w
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                s = pair_to_seqs.get(p)
                if s is not None:
                    s.discard(seq_idx)
                    if not s:
                        del pair_to_seqs[p]

        def _add_seq_pairs(seq_idx):
            seq = seqs[seq_idx]
            w = weights[seq_idx]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += w
                pair_to_seqs[p].add(seq_idx)

        while len(tok_to_id) < self.target_vocab_size and pair_counts:
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            a_id, b_id = best_pair
            merged_str = id_to_tok[a_id] + id_to_tok[b_id]
            if merged_str in tok_to_id:
                merged_id = tok_to_id[merged_str]
            else:
                merged_id = next_id
                next_id += 1
                tok_to_id[merged_str] = merged_id
                id_to_tok[merged_id] = merged_str

            self.merges.append((id_to_tok[a_id], id_to_tok[b_id]))

            affected_indices = list(pair_to_seqs.get(best_pair, ()))
            for seq_idx in affected_indices:
                seq = seqs[seq_idx]
                if len(seq) < 2:
                    continue

                _remove_seq_pairs(seq_idx)

                merged_seq = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a_id and seq[i + 1] == b_id:
                        merged_seq.append(merged_id)
                        i += 2
                    else:
                        merged_seq.append(seq[i])
                        i += 1

                seqs[seq_idx] = merged_seq
                if len(merged_seq) >= 2:
                    _add_seq_pairs(seq_idx)

        self.token_to_id = tok_to_id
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
        if not hasattr(self, "_special_id_set"):
            self._special_id_set = {
                tid for tid in (self.pad_id, self.bos_id, self.eos_id) if tid is not None
            }
        if isinstance(token_ids, tuple):
            return self._decode_tuple_cached(token_ids, strip_special)
        try:
            return self._decode_tuple_cached(tuple(token_ids), strip_special)
        except TypeError:
            special_ids = self._special_id_set
            chars = []
            for tid in token_ids:
                if strip_special and tid in special_ids:
                    continue
                tok = self.id_to_token.get(tid)
                if tok is not None:
                    chars.append(tok)
            return "".join(chars)

    def encode_prefix_batch(self, prefix_seqs, max_len=None):
        seq_len = int(self.max_len if max_len is None else max_len)
        pad_id = int(self.pad_id)

        if not prefix_seqs:
            return np.empty((0, seq_len), dtype=np.int64)

        batch = np.full((len(prefix_seqs), seq_len), pad_id, dtype=np.int64)
        for row_idx, seq in enumerate(prefix_seqs):
            if isinstance(seq, str):
                ids = self.encode_password(seq)
            else:
                ids = list(seq)
            if len(ids) > seq_len:
                ids = ids[-seq_len:]
            if ids:
                batch[row_idx, : len(ids)] = ids

        return batch