import threading
import queue
from typing import Dict, Tuple, Optional, Callable, Any
import torch

class RecStoreDataset:
    def __init__(
        self,
        dataloader,
        client,
        key_extractor: Callable[[Any], Dict[str, torch.Tensor]],
        prefetch_count: int = 2,
        enable_prefetch: bool = False,
    ):
        self._dataloader = dataloader
        self._client = client
        self._key_extractor = key_extractor
        self._prefetch_count = prefetch_count
        self._enable_prefetch = bool(enable_prefetch)
        self._thread: Optional[threading.Thread] = None
        self._queue = queue.Queue(maxsize=self._prefetch_count)
        self._stop = False
        self._exhausted = False
        self._producer_error: Exception | None = None
        self._iter = iter(self._dataloader)
        self._start_thread()

    def _producer(self):
        prefetch_fn = (
            getattr(self._client, "prefetch", None)
            if self._enable_prefetch and self._client is not None
            else None
        )
        try:
            while not self._stop:
                batch = next(self._iter)
                extracted = self._key_extractor(batch) or {}
                handles: Dict[str, Any] = {}
                if callable(prefetch_fn):
                    for key, ids in extracted.items():
                        if ids is None or ids.numel() == 0:
                            continue
                        handles[key] = prefetch_fn(ids)
                self._queue.put((batch, handles))
        except StopIteration:
            self._exhausted = True
            self._queue.put(None)
        except Exception as e:
            print(f"[RecStoreDataset] Error: {e}")
            self._producer_error = e
            self._exhausted = True
            self._queue.put(None)

    def _start_thread(self):
        self._thread = threading.Thread(target=self._producer, daemon=True)
        self._thread.start()

    def restart(self):
        self.stop(join=True)
        self._queue = queue.Queue(maxsize=self._prefetch_count)
        self._stop = False
        self._exhausted = False
        self._producer_error = None
        self._iter = iter(self._dataloader)
        self._start_thread()

    def __iter__(self):
        return self

    def __next__(self):
        item = self._queue.get()
        if item is None:
            if self._producer_error is not None:
                raise RuntimeError("RecStoreDataset producer failed") from self._producer_error
            if self._exhausted:
                self._queue.put_nowait(None)
            raise StopIteration
        return item

    def stop(self, join: bool = False):
        self._stop = True
        try:
            while True:
                self._queue.get_nowait()
        except Exception:
            pass
        if self._thread and self._thread.is_alive() and join:
            self._thread.join(timeout=1)
            if self._thread.is_alive():
                raise RuntimeError("RecStoreDataset producer thread did not stop cleanly")
