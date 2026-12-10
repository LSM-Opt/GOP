from concurrent.futures import ThreadPoolExecutor


class ReplicaPipeline:
    def __init__(self, replicas=3, depth=2, *, timeout=30):
        if (
            type(replicas) is not int
            or replicas != 3
            or type(depth) is not int
            or (depth not in (2, 3))
            or (timeout <= 0)
        ):
            raise ValueError("replica experiment requires 3 replicas and depth2/3")
        (self.replicas, self.depth) = (replicas, depth)
        self.timeout = timeout
        self.attention_pool = ThreadPoolExecutor(max_workers=replicas)
        self.ffn_pool = ThreadPoolExecutor(max_workers=1)
        self.pending = [None] * depth
        self.failed = self.closed = False
        self.running = False
        self.retained = []

    def run(self, layers, attention, submit, consume):
        if self.failed or self.closed or self.running or any(self.pending):
            raise RuntimeError("pipeline is poisoned, closed or already active")
        if type(layers) is not int or layers <= 0:
            raise ValueError("positive integer layer count required")
        self.running = True
        active = []

        def finish(mb):
            item = self.pending[mb]
            if item is not None:
                (layer, future) = item
                task = future.result(timeout=self.timeout)
                consume(mb, layer, task)
                self.pending[mb] = None

        try:
            for layer in range(layers):
                for mb in range(self.depth):
                    finish(mb)
                    active = [
                        self.attention_pool.submit(attention, mb, layer, replica)
                        for replica in range(self.replicas)
                    ]
                    outputs = [f.result(timeout=self.timeout) for f in active]
                    active = []
                    self.pending[mb] = (
                        layer,
                        self.ffn_pool.submit(submit, mb, layer, outputs),
                    )
            for mb in range(self.depth):
                finish(mb)
        except BaseException:
            self.failed = True
            self.retained.extend(active)
            self.retained.extend(p for p in self.pending if p is not None)
            raise
        finally:
            self.running = False

    def close(self):
        self.closed = True
        self.attention_pool.shutdown(wait=True, cancel_futures=True)
        self.ffn_pool.shutdown(wait=True, cancel_futures=True)
        errors = []
        for mb, item in enumerate(self.pending):
            if item is None:
                continue
            future = item[1]
            if future.cancelled() or future.exception() is not None:
                self.pending[mb] = None
                continue
            task = future.result()
            try:
                task.drain()
                self.pending[mb] = None
            except BaseException as error:
                self.retained.append(task)
                errors.append(error)
        if errors:
            self.failed = True
            raise RuntimeError("replica FFN tasks could not be drained") from errors[0]
