from collections import Counter
import numpy as np


class Tokenizer:
    def __init__(
        self,
        chars,
        maxlen,
        PASSWORD_END,
        embedding=False,
        padding_character=False,
        subword_vocab_size=1024,
        max_subword_len=6,
    ):
        self.base_chars = sorted(set(chars))
        if PASSWORD_END not in self.base_chars:
            self.base_chars.append(PASSWORD_END)

        self.maxlen = maxlen
        self.PASSWORD_END = PASSWORD_END
        self.embedding = embedding
        self.padding_character = padding_character
        self.subword_vocab_size = max(len(self.base_chars), int(subword_vocab_size))
        self.max_subword_len = max(2, int(max_subword_len))

        # Initialize vocabulary with single characters + PASSWORD_END
        self._set_vocab(self.base_chars)

    def _set_vocab(self, tokens):
        # Keep deterministic ordering while preserving base characters
        unique_tokens = []
        seen = set()
        for tok in tokens:
            if tok not in seen:
                seen.add(tok)
                unique_tokens.append(tok)

        self.tokens = unique_tokens
        self.token_indices = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.indices_token = {idx: tok for idx, tok in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)

        # Compatibility aliases expected by DataLoader / Guesser
        self.chars = self.tokens
        self.char_list = self.tokens
        self.char_indices = self.token_indices
        self.indices_char = self.indices_token

    def fit_subwords(self, corpus):
        """Build a unigram-style subword vocabulary from training passwords."""
        piece_counts = Counter()
        base_set = set(self.base_chars)

        for pwd in corpus:
            if not pwd:
                continue
            n = len(pwd)
            for start in range(n):
                max_end = min(n, start + self.max_subword_len)
                for end in range(start + 2, max_end + 1):
                    sub = pwd[start:end]
                    if all(ch in base_set for ch in sub):
                        piece_counts[sub] += 1

        slots_remaining = self.subword_vocab_size - len(self.base_chars)
        top_subwords = [
            piece for piece, _ in piece_counts.most_common(max(0, slots_remaining))
        ]
        self._set_vocab(list(self.base_chars) + top_subwords)

    def tokenize(self, text):
        """Greedily segment text into unigram subword tokens."""
        if not text:
            return []

        tokens = []
        idx = 0
        n = len(text)
        max_len = min(self.max_subword_len, n)

        while idx < n:
            matched = None
            upper = min(n, idx + max_len)
            for end in range(upper, idx, -1):
                candidate = text[idx:end]
                if candidate in self.token_indices:
                    matched = candidate
                    break

            if matched is None:
                # Fallback to single character if outside char_bag
                matched = text[idx]
                if matched not in self.token_indices:
                    self._set_vocab(self.tokens + [matched])

            tokens.append(matched)
            idx += len(matched)

        return tokens

    def pad_to_len(self, token_seq, maxlen=None):
        maxlen = maxlen if maxlen else self.maxlen
        seq = list(token_seq)
        if len(seq) > maxlen:
            return seq[len(seq) - maxlen :]
        if self.padding_character:
            seq = seq + ([self.PASSWORD_END] * (maxlen - len(seq)))
        return seq

    def encode_many(self, string_list, maxlen=None, y_vec=False):
        maxlen = maxlen if maxlen else self.maxlen
        tokenized_list = [
            self.pad_to_len(self.tokenize(x), maxlen) for x in string_list
        ]
        if self.embedding and not y_vec:
            x_vec = np.zeros(shape=(len(string_list), maxlen), dtype=np.int32)
        else:
            x_vec = np.zeros(
                (len(string_list), maxlen, self.vocab_size), dtype=np.float32
            )

        for i, tok_seq in enumerate(tokenized_list):
            self.encode_into(x_vec[i], tok_seq)
        return x_vec

    def y_encode_into(self, Y, target_tokens):
        for i, tok in enumerate(target_tokens):
            idx = self.token_indices.get(tok, self.token_indices[self.PASSWORD_END])
            Y[i, idx] = 1.0

    def encode_into(self, X, tok_seq):
        for i, tok in enumerate(tok_seq):
            idx = self.token_indices.get(tok)
            if idx is None:
                continue
            if len(X.shape) == 1:
                X[i] = idx
            elif len(X.shape) == 2:
                X[i, idx] = 1.0
            else:
                raise Exception(
                    "Code should never reach here, dimension of X can only be 1 or 2"
                )

    def encode(self, text, maxlen=None):
        maxlen = maxlen if maxlen else self.maxlen
        tok_seq = self.pad_to_len(self.tokenize(text), maxlen)
        if self.embedding:
            X = np.zeros((maxlen,), dtype=np.int32)
        else:
            X = np.zeros((maxlen, self.vocab_size), dtype=np.float32)

        self.encode_into(X, tok_seq)
        return X

    def get_char_index(self, token):
        return self.token_indices[token]

    def translate(self, astring):
        return astring
    