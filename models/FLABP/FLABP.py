import os
from typing import Generator
import torch
import torch.nn.functional as F
from tqdm import tqdm
import heapq
import gc
import gzip
import tempfile
import shutil
import heapcy

from script.test.model import Model

from models.FLABP.architecture import LSTM
from models.FLABP.fla_utils.dataloader import DataLoader
from models.FLABP.fla_utils.tokenizer import BPETokenizer
from models.FLABP.guesser import Guesser


def get_lower_probability_threshold(n_samples):
    n_samples = int(n_samples)
    if n_samples <= 10**6:
        return 0.00000001
    elif n_samples <= 10**7:
        return 0.000000001
    elif n_samples <= 5 * (10**8):
        return 0.0000000001
    else:
        return 0.00000000001


class FLABP(Model):
    def __init__(self, settings):
        self.model = None
        self.optimizer = None

        super().__init__(settings)

    def prepare_data(self, train_passwords, test_passwords, max_length):
        return DataLoader(train_passwords, test_passwords, max_length, self.params)

    def load(self, file_to_load):
        try:
            state_dicts = torch.load(file_to_load, map_location=self.device)
            if "tokenizer_state" in state_dicts and hasattr(self, "data"):
                self.data.tokenizer = BPETokenizer.from_state_dict(state_dicts["tokenizer_state"])
            self.init_model()
            self.model.load_state_dict(state_dicts["model"])
            if "optimizer" in state_dicts and self.optimizer is not None:
                self.optimizer.load_state_dict(state_dicts["optimizer"])
            return 1
        except Exception as e:
            print(f"Exception: {e}")
            return 0

    def init_model(self):
        self.params["eval"]["evaluation_batch_size"] = self.n_samples + 1
        lstm_hidden_size = self.params["train"]["lstm_hidden_size"]
        dense_hidden_size = self.params["train"]["dense_hidden_size"]
        embedding_dim = self.params.get("train", {}).get("embedding_dim", 128)
        context_len = getattr(self.data, "max_token_len", self.data.max_length + 1)
        vocab_size = self.data.tokenizer.vocab_size
        pad_id = self.data.tokenizer.pad_id

        self.model = LSTM(
            lstm_hidden_size=lstm_hidden_size,
            dense_hidden_size=dense_hidden_size,
            vocab_size=vocab_size,
            context_len=context_len,
            pad_id=pad_id,
            embedding_dim=embedding_dim,
        ).to(self.device)

        lr = self.params.get("train", {}).get("learning_rate", 0.001)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_step(self, x_train, y_train):
        self.model.train()
        self.optimizer.zero_grad()

        y_pred = self.model(x_train)

        train_loss = F.cross_entropy(y_pred, y_train, ignore_index=self.data.tokenizer.pad_id)
        train_loss.backward()

        self.optimizer.step()

    def train(self):
        print("[I] - Launching training")

        epochs = self.params["train"]["epochs"]
        batch_size = self.params["train"]["batch_size"]

        current_epoch = 0
        n_matches = 0
        n_passwords = self.data.get_train_size()

        checkpoint_frequency = self.params["eval"]["checkpoint_frequency"]

        self.init_model()

        while current_epoch < epochs:
            print(f"Epoch: {current_epoch + 1} / {epochs}")

            progress_bar = tqdm(
                range(n_passwords), desc="Epoch {}/{}".format(current_epoch, epochs)
            )

            for x_batch, y_batch in self.data.get_batches(batch_size, is_train=True):
                x_train = torch.tensor(x_batch, dtype=torch.long, device=self.device)
                y_train = torch.tensor(y_batch, dtype=torch.long, device=self.device)

                self.train_step(x_train, y_train)
                progress_bar.update(batch_size)

            progress_bar.close()

            if current_epoch % checkpoint_frequency == 0:
                matches, _, _ = self.evaluate(n_samples=10**6, validation_mode=True)
                if matches >= n_matches:
                    n_matches = matches
                    obj = {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "tokenizer_state": self.data.tokenizer.to_state_dict(),
                    }
                    self.save(obj)

            current_epoch += 1

    def eval_init(self, n_samples, evaluation_batch_size):
        self.model.eval()
        eval_dict = {
            "n_samples": n_samples,
            "output_file": os.path.join(self.path_to_guesses_dir, "total_guesses.gz"),
        }
        return eval_dict

    def sample(self, evaluation_batch_size, eval_dict) -> Generator[str, None, None] | set[str]:
        import time

        t_start = time.perf_counter()
        n_samples = int(eval_dict["n_samples"])
        lower_probability_threshold: float = get_lower_probability_threshold(n_samples)

        os.makedirs(os.path.dirname(os.path.abspath(eval_dict["output_file"])), exist_ok=True)

        t0 = time.perf_counter()
        guesser = Guesser(
            model=self.model,
            params=self.params,
            data=self.data,
            lower_probability_threshold=lower_probability_threshold,
            output_file=eval_dict["output_file"],
            device=self.device,
        )
        n_gen: int = guesser.complete_guessing()
        t_guess = time.perf_counter() - t0
        print(f"[I] - Generated {n_gen} passwords in {t_guess:.2f}s (thresh={lower_probability_threshold})", flush=True)

        t0 = time.perf_counter()
        print("[I] - Creating Temporary file", flush=True)
        tmpfile = tempfile.NamedTemporaryFile(delete=False)
        temp_file_name: str = tmpfile.name
        try:
            with gzip.open(eval_dict["output_file"], "rb") as fopen, tmpfile:
                shutil.copyfileobj(fopen, tmpfile, length=1024 * 1024)
        finally:
            if not tmpfile.closed:
                tmpfile.close()
        t_decomp = time.perf_counter() - t0
        print(f"[I] - Decompressed temp file in {t_decomp:.2f}s", flush=True)

        t0 = time.perf_counter()
        print("[I] - Opening Temporary file", flush=True)
        min_heap_n_most_prob: heapcy.Heap = heapcy.Heap(n_samples)
        heappush = heapcy.heappush
        heappushpop = heapcy.heappushpop
        has_cap = n_samples > 0

        with open(temp_file_name, "rb", buffering=1024 * 1024) as f_open:
            readline = f_open.readline
            tell = f_open.tell
            while True:
                offset: int = tell()
                line: bytes = readline()
                if not line:
                    break

                line_clean: bytes = line.rstrip(b"\r\n\b ")
                if not line_clean:
                    continue
                sep_idx: int = line_clean.rfind(b" ")
                if sep_idx == -1:
                    continue

                prob: float = float(line_clean[sep_idx + 1 :])
                if not has_cap:
                    continue
                if len(min_heap_n_most_prob) < n_samples:
                    heappush(min_heap_n_most_prob, prob, offset)
                else:
                    heappushpop(min_heap_n_most_prob, prob, offset)
        t_heap = time.perf_counter() - t0
        print(f"[I] - Heap scan finished in {t_heap:.2f}s", flush=True)

        t0 = time.perf_counter()
        print("[I] - Getting nlargest", flush=True)
        offsets: list[int] = [x[1] for x in heapcy.nlargest(min_heap_n_most_prob, n_samples)]
        del min_heap_n_most_prob
        gc.collect()
        t_nlargest = time.perf_counter() - t0
        print(
            f"[I] - nlargest finished in {t_nlargest:.2f}s | total sample={time.perf_counter() - t_start:.2f}s",
            flush=True,
        )

        eval_dict["tempfilename"] = temp_file_name

        print("[I] - Returning String Generator", flush=True)
        gen = heapcy.string_generator(temp_file_name, offsets)
        if evaluation_batch_size < n_samples:
            return set(gen)
        return gen

    def guessing_strategy(self, evaluation_batch_size, eval_dict):
        pass

    def post_sampling(self, eval_dict):
        gc.collect()
        for key in ("output_file", "tempfilename"):
            path = eval_dict.get(key)
            if path and os.path.exists(path):
                os.remove(path)
