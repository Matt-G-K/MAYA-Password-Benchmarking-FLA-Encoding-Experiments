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
import time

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

    def _python_string_generator(self, temp_file_name: str, offsets, n_samples: int):
        t0 = time.perf_counter()
        count = 0
        with open(temp_file_name, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.rstrip("\r\n")
                if not s:
                    continue
                if "\t" in s:
                    s = s.rsplit("\t", 1)[0]
                yield s
                count += 1
                if n_samples and count >= n_samples:
                    break
        print(
            f"[I] - Python generator yielded {count} items in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )


    def sample(self, evaluation_batch_size, eval_dict) -> Generator[str, None, None] | set[str]:
        lower_probability_threshold: float = get_lower_probability_threshold(
            eval_dict["n_samples"]
        )
        guesser = Guesser(
            model=self.model,
            params=self.params,
            data=self.data,
            lower_probability_threshold=lower_probability_threshold,
            output_file=eval_dict["output_file"],
            device=self.device,
        )
        n_gen: int = guesser.complete_guessing()

        print(f"[I] - Generated {n_gen} passwords")
        print("[I] - Creating Temporary file")
        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            with gzip.open(eval_dict["output_file"]) as fopen:
                shutil.copyfileobj(fopen, tmpfile)
                temp_file_name: str = tmpfile.name

        print("[I] - Opening Temporary file")
        with open(temp_file_name, "rb") as f_open:
            min_heap_n_most_prob: heapcy.Heap = heapcy.Heap(eval_dict["n_samples"])
            while True:
                offset: int = f_open.tell()
                line: bytes = f_open.readline()
                if not line:
                    break

                line_clean: bytes = line.rstrip(b"\r\n\b")
                parts: list[bytes] = line_clean.rsplit(b" ", 1)
                if len(parts) != 2:
                    continue

                prob: float = float(parts[1].decode(encoding="ascii").strip())
                if len(min_heap_n_most_prob) < eval_dict["n_samples"]:
                    heapcy.heappush(min_heap_n_most_prob, prob, offset)
                else:
                    heapcy.heappushpop(min_heap_n_most_prob, prob, offset)

        offsets: list[int] = []

        print("[I] - Getting nlargest")
        for x in heapcy.nlargest(min_heap_n_most_prob, eval_dict["n_samples"]):
            offsets.append(x[1])

        del min_heap_n_most_prob

        eval_dict["tempfilename"] = temp_file_name

        t_gen = time.perf_counter()
        print("[I] - Returning String Generator", flush=True)

        # Swap to _python_string_generator(temp_file_name, offsets, eval_dict["n_samples"])
        # if heapcy.string_generator stalls or is too slow
        gen = heapcy.string_generator(temp_file_name, offsets)

        if evaluation_batch_size < eval_dict["n_samples"]:
            t_set = time.perf_counter()
            print("[I] - Materializing set(gen) for batch evaluation...", flush=True)
            result_set = set(gen)
            print(
                f"[I] - Materialized {len(result_set)} items into set in {time.perf_counter() - t_set:.2f}s",
                flush=True,
            )
            return result_set

        print(
            f"[I] - Created generator in {time.perf_counter() - t_gen:.2f}s",
            flush=True,
        )
        return gen

    def guessing_strategy(self, evaluation_batch_size, eval_dict):
        pass

    def post_sampling(self, eval_dict):
        gc.collect()
        for key in ("output_file", "tempfilename"):
            path = eval_dict.get(key)
            if path and os.path.exists(path):
                os.remove(path)

