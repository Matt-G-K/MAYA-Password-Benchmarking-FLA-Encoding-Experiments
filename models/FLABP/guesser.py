import gzip
import numpy as np
import torch
import torch.nn.functional as F


class Guesser:
    def __init__(self, model, params, data, lower_probability_threshold, output_file, device):
        self.model = model
        self.data = data
        self.tokenizer = data.tokenizer
        self.max_len = data.max_length
        self.max_token_len = data.max_token_len
        self.params = params
        self.lower_probability_threshold = lower_probability_threshold
        self.chunk_size_guesser = params["eval"]["chunk_size_guesser"]
        self.n_generated_passwords = 0

        self.output_file = output_file
        self.device = device
        self.allowed_chars = set(data.char_bag)

        self.eos_id = getattr(self.tokenizer, "eos_id", None)
        self.bos_id = getattr(self.tokenizer, "bos_id", None)
        self.pad_id = getattr(self.tokenizer, "pad_id", None)
        self._special_ids = {
            tid for tid in (self.eos_id, self.bos_id, self.pad_id) if tid is not None
        }

        # Cache single-token decoded lengths and full sequence decoded strings
        self._token_len_cache: dict[int, int] = {}
        self._seq_str_cache: dict[tuple[int, ...], str] = {(): ""}

    def _get_token_decoded_len(self, tok_id: int) -> int:
        cached = self._token_len_cache.get(tok_id)
        if cached is not None:
            return cached
        # Measure incremental length added by a single token relative to empty context
        tok_str = self.tokenizer.decode_ids([tok_id])
        length = len(tok_str)
        self._token_len_cache[tok_id] = length
        return length

    def _get_decoded_str(self, token_seq: list[int]) -> str:
        key = tuple(token_seq)
        cached = self._seq_str_cache.get(key)
        if cached is not None:
            return cached
        decoded = self.tokenizer.decode_ids(token_seq)
        # Bound cache memory so long runs do not grow unbounded
        if len(self._seq_str_cache) < 250_000:
            self._seq_str_cache[key] = decoded
        return decoded

    def generate(self, x_token_ids):
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_token_ids)
            probs = F.softmax(logits, dim=-1)
            probs_np = probs.detach().cpu().numpy()
        return probs_np

    def _is_valid_password(self, pwd):
        if not pwd:
            return False
        if len(pwd) < 4 or len(pwd) > self.max_len:
            return False
        return all(c in self.allowed_chars for c in pwd)

    def _emit_if_valid(self, token_seq, prob, file_buffer):
        if prob < self.lower_probability_threshold:
            return
        pwd = self._get_decoded_str(token_seq)
        if self._is_valid_password(pwd):
            file_buffer.append(f"{pwd} {prob}\n")
            self.n_generated_passwords += 1

    def conditional_probs_many(self, prefix_seqs):
        x_np = self.tokenizer.encode_prefix_batch(prefix_seqs, self.max_token_len)
        x_tensor = torch.tensor(x_np, dtype=torch.long, device=self.device)
        return self.generate(x_tensor)

    def next_nodes(self, token_seq, prob, pred_probs, file_buffer, approx_len=0):
        total_preds = pred_probs.astype(np.float64, copy=False) * prob

        if len(token_seq) >= self.max_token_len:
            if self.eos_id is not None and self.eos_id < len(total_preds):
                eos_prob = float(total_preds[self.eos_id])
                self._emit_if_valid(token_seq, eos_prob, file_buffer)
            return []

        above_indices = np.flatnonzero(total_preds >= self.lower_probability_threshold)
        next_nodes_list = []

        for idx in above_indices:
            tok_id = int(idx)
            if tok_id in self._special_ids and tok_id != self.eos_id:
                continue

            chain_prob = float(total_preds[tok_id])

            if self.eos_id is not None and tok_id == self.eos_id:
                self._emit_if_valid(token_seq, chain_prob, file_buffer)
            else:
                # Fast upper-bound length check before calling full BPE detokenizer
                est_len = approx_len + self._get_token_decoded_len(tok_id)
                if est_len <= self.max_len + 2:
                    next_seq = token_seq + [tok_id]
                    exact_len = len(self._get_decoded_str(next_seq))
                    if exact_len <= self.max_len:
                        next_nodes_list.append((next_seq, chain_prob, exact_len))

        return next_nodes_list

    def super_node_recur(self, node_list, file):
        if not node_list:
            return

        prefix_seqs = [node[0] for node in node_list]
        predictions = self.conditional_probs_many(prefix_seqs)

        node_batch = []
        file_buffer = []

        for i, item in enumerate(node_list):
            token_seq, prob = item[0], item[1]
            approx_len = item[2] if len(item) > 2 else len(self._get_decoded_str(token_seq))
            for next_node in self.next_nodes(
                token_seq, prob, predictions[i], file_buffer, approx_len=approx_len
            ):
                node_batch.append(next_node)
                if len(node_batch) == self.chunk_size_guesser:
                    self.super_node_recur(node_batch, file)
                    node_batch = []

            if len(file_buffer) >= 1_000_000:
                file.writelines(file_buffer)
                file_buffer.clear()

        if file_buffer:
            file.writelines(file_buffer)
            file_buffer.clear()

        if node_batch:
            self.super_node_recur(node_batch, file)

    def _recur(self, file, start_seq, start_prob):
        self.super_node_recur([(start_seq, start_prob, 0)], file)

    def guess(self, start_seq=None, prob=1.0):
        # Match encode_password convention: pass [bos_id] only if encode_password prepends bos_id
        initial_seq = [] if start_seq is None else list(start_seq)
        with gzip.open(self.output_file, "at", encoding="utf-8") as file:
            self._recur(file, initial_seq, prob)

    def complete_guessing(self, start_seq=None, start_prob=1.0):
        self.guess(start_seq, start_prob)
        return self.n_generated_passwords
    