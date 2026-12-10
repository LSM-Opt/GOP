import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import nullcontext


class RoutedFuture:
    def __init__(self, owner, hidden):
        (self.owner, self.hidden) = (owner, hidden)
        self.future = self.inputs = self.task = None
        self.outputs = None
        self.consumed = False

    def wait(self, timeout=30):
        if self.consumed:
            raise RuntimeError("routing result already consumed")
        deadline = time.monotonic() + timeout
        try:
            try:
                self.future.result(timeout=timeout)
            except FutureTimeoutError as error:
                raise TimeoutError("CPU router completion deadline") from error
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("CPU router completion deadline")
            result = self.task.wait(timeout=remaining)
            if time.monotonic() >= deadline:
                raise TimeoutError("routed FFN completion deadline")
            self.consumed = True
            self.owner.pending.remove(self)
            self.owner.completed += 1
            return result
        except BaseException:
            self.owner.failed = True
            raise


class RouterWorker:
    def __init__(self, *, initializer=None, capacity=2, context=nullcontext):
        self.pending = set()
        self.completed = self.submitted = self.max_pending = 0
        self.closed = self.failed = False
        self.capacity = capacity
        self.context = context
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="afd-router", initializer=initializer
        )
        self.executor.submit(lambda: None).result(timeout=30)

    def submit(
        self,
        hidden,
        prepare,
        launch,
    ):
        if self.closed or self.failed or len(self.pending) >= self.capacity:
            raise RuntimeError("CPU router queue closed, failed or full")
        item = RoutedFuture(self, hidden)
        self.pending.add(item)
        try:
            item.future = self.executor.submit(self._run, item, prepare, launch)
        except BaseException:
            self.failed = True
            raise
        self.submitted += 1
        self.max_pending = max(self.max_pending, len(self.pending))
        return item

    def _run(self, item, prepare, launch):
        with self.context():
            self._prepare_and_launch(item, prepare, launch)

    def _prepare_and_launch(self, item, prepare, launch):
        if self.failed:
            raise RuntimeError("CPU router worker poisoned")
        try:
            item.inputs = prepare(item.hidden)
            item.task = launch(*item.inputs)
            item.outputs = getattr(item.task, "outputs", None)
        except BaseException:
            self.failed = True
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=True, cancel_futures=True)
            errors = []
            for item in tuple(self.pending):
                try:
                    if item.task is not None:
                        item.task.wait(timeout=30)
                    item.consumed = True
                    self.pending.remove(item)
                except BaseException as error:
                    errors.append(error)
            if errors:
                self.failed = True
                raise RuntimeError("FFN tasks could not be drained") from errors[0]
