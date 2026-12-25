import os
import random
import numpy as np
import torch
import json
from torch.utils.data import IterableDataset


class LocalVectorDataset(IterableDataset):
    """Stream samples from preprocessed .npy shards on EOS or local storage."""

    def __init__(self, base_dir, per_class_limit=None, shuffle_file_order=True, classnames=None, folder_map=None,
                 column_index=None, interleave_files=1, shuffle_seed=None):
        super().__init__()
        # Order of the files when shuffle_file_order is set. None: drawn from Python's global generator
        # (which L.seed_everything seeds). Which events are used never depends on it, see _plan_files.
        self.shuffle_seed = shuffle_seed
        # >1: each worker keeps this many files open (memory-mapped) and takes rows from them
        # round-robin, so batches mix classes even when the ShuffleBuffer is smaller than a file.
        # 1 = stream one file after another (original behaviour).
        self.interleave_files = max(1, int(interleave_files))
        self.base_dir = base_dir
        # Optional column selection (see src/data/feature_slicing.py), applied to every sample.
        self.column_index = None if column_index is None else np.asarray(column_index, dtype=np.int64)
        self.per_class_limit = per_class_limit
        self.shuffle = shuffle_file_order

        # Either find all class directories or use provided class names and folder map
        if classnames is None:
            class_dirs = [
                os.path.join(self.base_dir, folder)
                for folder in os.listdir(self.base_dir)
                if os.path.isdir(os.path.join(self.base_dir, folder))
            ]
        else:
            folder_names = []
            for cname in classnames:
                if folder_map and cname in folder_map:
                    folder_names.append(folder_map[cname])
                else:
                    raise ValueError(f"Class name {cname} not found in folder_map.")
            class_dirs = [os.path.join(self.base_dir, d) for d in folder_names]
            for d in class_dirs:
                if not os.path.isdir(d):
                    raise ValueError(f"Provided folder name {d} is not a directory in base_dir {self.base_dir}")

        self.class_dirs = class_dirs

        all_files = []
        for class_dir in self.class_dirs:
            # sorted: os.listdir order is arbitrary and can differ between copies of the same data
            files_x = sorted(f for f in os.listdir(class_dir) if f.endswith("_x.npy"))
            for fx in files_x:
                all_files.append((class_dir, fx))

        self.all_files = all_files

        self.file_plan = self._plan_files()

    def _plan_files(self):
        """[(class_dir, x_file, rows to read)] in file order; ``None`` rows = the whole file.

        The per-class limit is shared out over files here, before files are split between DataLoader
        workers. (Dividing the limit by num_workers instead under-delivers every class that has
        fewer files than there are workers.)

        The limit is applied to the files in sorted order, so the same events are used in every run
        and for every seed: whole files first, then the first rows of the next one. Only afterwards
        is the file order shuffled. (Shuffling first made the events themselves change from run to
        run whenever a class stored more events than the limit.)"""
        if self.per_class_limit is None:
            return self._alternate_classes(self._shuffled([(d, fx, None) for d, fx in self.all_files]))
        plan, taken = [], {}
        for class_dir, fx in self.all_files:
            remain = self.per_class_limit - taken.get(class_dir, 0)
            if remain <= 0:
                continue
            n = len(np.load(os.path.join(class_dir, fx.replace("_x.npy", "_y.npy")), mmap_mode="r"))
            rows = min(remain, n)
            taken[class_dir] = taken.get(class_dir, 0) + rows
            if rows > 0:
                plan.append((class_dir, fx, rows))
        return self._alternate_classes(self._shuffled(plan))

    def _shuffled(self, plan):
        """Training only: the planned files in a random order (seeded by ``shuffle_seed`` if given)."""
        if self.shuffle:
            seed = random.getrandbits(64) if self.shuffle_seed is None else self.shuffle_seed
            random.Random(seed).shuffle(plan)
        return plan

    def _alternate_classes(self, plan):
        """Training only: order files class by class in turn (A1 B1 C1 A2 B2 ...), so any window of
        ``interleave_files`` >= number of classes covers all classes."""
        if not self.shuffle:
            return plan
        seen, keyed = {}, []
        for f in plan:
            seen[f[0]] = seen.get(f[0], 0) + 1
            keyed.append((seen[f[0]], f))
        return [f for _, f in sorted(keyed, key=lambda t: t[0])]   # stable: keeps the random order

    @staticmethod
    def _worker_rows(rows, worker_id, num_workers):
        """This worker's contiguous share [start, end) of a file's rows."""
        return rows * worker_id // num_workers, rows * (worker_id + 1) // num_workers

    def __iter__(self):
        # --- Worker setup ---
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker_info.id, worker_info.num_workers

        # Every worker reads its own slice of every file. Handing out whole files instead gives each
        # worker only some classes and different amounts of data, so epochs end on a skewed class mix.
        if self.interleave_files > 1:
            yield from self._iter_interleaved(worker_id, num_workers)
            return

        # --- Iterate files ---
        for class_dir, fx, rows in self.file_plan:
            fy = fx.replace("_x.npy", "_y.npy")

            # Memory-map (efficient lazy loading)
            X = np.load(os.path.join(class_dir, fx), mmap_mode="r")
            y = np.load(os.path.join(class_dir, fy), mmap_mode="r")

            for i in range(*self._worker_rows(len(y) if rows is None else rows, worker_id, num_workers)):
                row = X[i] if self.column_index is None else X[i, self.column_index]
                yield torch.from_numpy(np.array(row, copy=True)).float(), torch.tensor(y[i]).long()

    def _iter_interleaved(self, worker_id=0, num_workers=1):
        """Round-robin over up to ``interleave_files`` open files; yields the same samples as the
        sequential path. With at least one slot per class, a finished file is replaced by the next
        file of the same class, so every class keeps one file open and classes stay evenly mixed
        even when their files differ in size."""
        pending = list(self.file_plan)
        active = []  # [X, y, next_row, end_row, class_dir]
        per_class_slots = self.interleave_files >= len({f[0] for f in pending})

        def open_next(prefer=None):
            while pending:
                k = 0
                if per_class_slots and prefer is not None:
                    k = next((i for i, f in enumerate(pending) if f[0] == prefer), 0)
                class_dir, fx, rows = pending.pop(k)
                X = np.load(os.path.join(class_dir, fx), mmap_mode="r")
                y = np.load(os.path.join(class_dir, fx.replace("_x.npy", "_y.npy")), mmap_mode="r")
                start, end = self._worker_rows(len(y) if rows is None else rows, worker_id, num_workers)
                if end > start:
                    return [X, y, start, end, class_dir]
            return None

        while len(active) < self.interleave_files:
            f = open_next()
            if f is None:
                break
            active.append(f)

        j = 0
        while active:
            j %= len(active)
            f = active[j]
            X, y, i = f[0], f[1], f[2]
            row = X[i] if self.column_index is None else X[i, self.column_index]
            yield torch.from_numpy(np.array(row, copy=True)).float(), torch.tensor(y[i]).long()
            f[2] += 1
            if f[2] >= f[3]:
                nxt = open_next(prefer=f[4])
                if nxt is None:
                    active.pop(j)
                    continue
                active[j] = nxt
            j += 1



class ShuffleBuffer(IterableDataset):
    """Shuffle streaming samples from an IterableDataset."""

    def __init__(self, dataset, buffer_size=20000):
        super().__init__()
        self.dataset = dataset
        self.buffer_size = buffer_size

    def __iter__(self):
        seed = torch.initial_seed() % 2**32
        rng = random.Random(seed)
        buf = []

        for sample in self.dataset:
            buf.append(sample)
            if len(buf) >= self.buffer_size:
                idx = rng.randrange(len(buf))
                yield buf.pop(idx)

        while buf:
            idx = rng.randrange(len(buf))
            yield buf.pop(idx)
