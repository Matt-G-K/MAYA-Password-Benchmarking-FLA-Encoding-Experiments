import gzip
import time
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
        self._last_log_time = time.perf_counter()

        self.output_file = output_file
        self.device = device
        self.allowed_chars = set(data.char_bag)

        self.eos_id = getattr(self.tokenizer, "eos_id", None)
        self.bos_id = getattr(self.tokenizer, "bos_id", None)
        self.pad_id = getattr(self.tokenizer, "pad_id", None)
        self._special_ids = {
            tid for tid in (self.eos_id, self.bos_id, self.pad_id) if tid is not None
        }
        self._eos_only = self.eos_id is not None

    def generate(self, x_token_ids):
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_token_ids)
            probs = F.softmax(logits, dim=-1)
            return probs.detach().cpu().numpy().astype(np.float64)

    def _is_valid_password(self, pwd):
        if not pwd:
            return False
        n = len(pwd)
        if n < 4 or n > self.max_len:
            return False
        allowed = self.allowed_chars
        for ch in pwd:
            if ch not in allowed:
                return False
        return True

    def _emit_decoded_if_valid(self, pwd, prob, file_buffer):
        if prob < self.lower_probability_threshold:
            return
        
        if self._is_valid_password(pwd):
            file_buffer.append(f"{pwd} {prob}\n")
            self.n_generated_passwords += 1

    def _emit_if_valid(self, token_seq, prob, file_buffer):
        if prob < self.lower_probability_threshold:
            return
        pwd = self.tokenizer.decode_ids(token_seq)
        self._emit_decoded_if_valid(pwd, prob, file_buffer)

    def conditional_probs_many(self, prefix_seqs):
        x_np = self.tokenizer.encode_prefix_batch(prefix_seqs, self.max_token_len)
        x_tensor = torch.from_numpy(x_np).to(self.device, dtype=torch.long)
        return self.generate(x_tensor)

    def next_nodes(self, token_seq, prob, pred_probs, file_buffer):
        total_preds = pred_probs * prob
        thresh = self.lower_probability_threshold
        eos_id = self.eos_id
        special_ids = self._special_ids
        max_len = self.max_len

        if len(token_seq) >= self.max_token_len:
            if eos_id is not None and eos_id < len(total_preds):
                eos_prob = float(total_preds[eos_id])
                self._emit_if_valid(token_seq, eos_prob, file_buffer)
            return []

        above_indices = np.flatnonzero(total_preds >= thresh)
        if above_indices.size == 0:
            return []

        next_nodes_list = []
        parent_decoded = None

        for idx in above_indices:
            tok_id = int(idx)
            if tok_id in special_ids and tok_id != eos_id:
                continue

            chain_prob = float(total_preds[tok_id])

            if eos_id is not None and tok_id == eos_id:
                if parent_decoded is None:
                    parent_decoded = self.tokenizer.decode_ids(token_seq)
                self._emit_decoded_if_valid(parent_decoded, chain_prob, file_buffer)
            else:
                next_seq = token_seq + [tok_id]
                decoded_so_far = self.tokenizer.decode_ids(next_seq)
                if len(decoded_so_far) <= max_len:
                    next_nodes_list.append((next_seq, chain_prob))

        return next_nodes_list

    def _flush_buffer(self, file_buffer, gz_file):
        if not file_buffer:
            return
        gz_file.write("".join(file_buffer))
        file_buffer.clear()

        now = time.perf_counter()
        if now - self._last_log_time >= 30.0:
            print(
                f"[Guesser] generated={self.n_generated_passwords} | elapsed={now - self._start_time:.1f}s",
                flush=True,
            )
            self._last_log_time = now

    def super_node_recur(self, node_list, gz_file):
        if not node_list:
            return

        prefix_seqs = [node[0] for node in node_list]
        predictions = self.conditional_probs_many(prefix_seqs)

        node_batch = []
        file_buffer = []
        chunk_limit = self.chunk_size_guesser

        for i, (token_seq, prob) in enumerate(node_list):
            for next_node in self.next_nodes(token_seq, prob, predictions[i], file_buffer):
                node_batch.append(next_node)
                if len(node_batch) == chunk_limit:
                    self.super_node_recur(node_batch, gz_file)
                    node_batch = []

            if len(file_buffer) >= 250_000:
                self._flush_buffer(file_buffer, gz_file)

        self._flush_buffer(file_buffer, gz_file)

        if node_batch:
            self.super_node_recur(node_batch, gz_file)

    def _recur(self, gz_file, start_seq, start_prob):
        self.super_node_recur([(start_seq, start_prob)], gz_file)

    def guess(self, start_seq=None, prob=1.0):
        initial_seq = [] if start_seq is None else list(start_seq)
        self._start_time = time.perf_counter()
        self._last_log_time = self._start_time

        raw_f = open(self.output_file, "ab", buffering=1024 * 1024)
        try:
            with gzip.GzipFile(fileobj=raw_f, mode="ab", compresslevel=3) as gz_raw:
                import io

                with io.TextIOWrapper(gz_raw, encoding="utf-8", write_through=False) as text_f:
                    self._recur(text_f, initial_seq, prob)
                    text_f.flush()
        finally:
            raw_f.close()

    def complete_guessing(self, start_seq=None, start_prob=1.0):
        self.guess(start_seq, start_prob)
        return self.n_generated_passwords
    