import time

from .contracts import PipelineRunResult


class LocalTask:
    def __init__(self, task, inputs, owner, transform=None):
        (self.task, self.inputs, self.owner) = (task, inputs, owner)
        self.outputs = getattr(task, "outputs", None)
        self.transform = transform
        self.consumed = False

    def resolve(self):
        if self.consumed or self.owner.failed:
            raise RuntimeError("local task already consumed or owner poisoned")
        started = time.monotonic_ns()
        try:
            output = self.task.wait(timeout=30)
            if time.monotonic_ns() - started >= 30000000000:
                raise TimeoutError("local SDK completion deadline")
            result = self.transform(output) if self.transform else output
            self.consumed = True
            return result
        except BaseException:
            self.owner.failed = True
            self.owner.retained.append(self)
            raise

    def drain(self):
        if not self.consumed:
            self.task.wait(timeout=30)
            self.consumed = True


class FastCoordinator:
    def __init__(self, backend):
        self.backend = backend
        self.clients = []
        self.prepared = self.failed = False
        self.retained = []
        self.counts = {"prefill": 0, "decode": 0}

    def endpoint_type(self):
        owner = self

        class Endpoint:
            def __init__(self, *, contract, microbatch_index):
                (self.index, self.contract) = (microbatch_index, contract)
                (self.plan, self.cursor, self.pending) = ((), 0, None)
                self.ready = self.closed = False
                self.completion_buffer = None
                owner.clients.append(self)

            def bind_plan(self, plan):
                self.plan = tuple(plan)

            def bind_completion_buffer(self, tensor):
                self.completion_buffer = tensor

            @staticmethod
            def prepare_wait_group(clients):
                depth = getattr(
                    getattr(owner.backend, "profile", None), "pipeline_depth", 2
                )
                if len(clients) != depth or {c.index for c in clients} != set(
                    range(depth)
                ):
                    raise ValueError("local microbatch set does not match profile")

            def wait_until_ready(self):
                if not owner.prepared:
                    owner.backend.compile()
                    owner.backend.serving = True
                    owner.prepared = True
                self.ready = True

            def submit_tensor(self, tensor):
                if owner.failed or self.pending is not None or self.closed:
                    raise RuntimeError("local slot unavailable")
                entry = self.plan[self.cursor]
                (task, output) = owner.backend.execute(entry, tensor)
                self.pending = (
                    LocalTask(task, tensor, owner) if task is not None else output
                )

            def complete(self):
                item = self.pending
                if item is None or owner.failed:
                    raise RuntimeError("local slot has no usable pending result")
                entry = self.plan[self.cursor]
                result = item.resolve() if isinstance(item, LocalTask) else item
                if entry.phase == "decode":
                    self.completion_buffer.copy_(result)
                    result = self.completion_buffer
                self.pending = None
                self.cursor += 1
                owner.counts[entry.phase] += 1
                return result

            def abort(self):
                owner.failed = True
                if self.pending is not None:
                    owner.retained.append(self.pending)
                self.closed = True

            def close(self):
                if self.closed:
                    return
                if self.pending is not None or self.cursor != len(self.plan):
                    raise RuntimeError("incomplete local plan")
                self.closed = True

        return Endpoint


class FixedLocalPipeline:
    def __init__(
        self,
        *,
        backend,
        phase,
        microbatch_count,
        layer_count,
        attention,
        submit_ffn,
        merge,
        on_error,
        **unused,
    ):
        if microbatch_count not in (2, 3):
            raise ValueError("fixed wavefront supports depth two or three")
        self.microbatch_count = microbatch_count
        (self.backend, self.phase, self.layers) = (backend, phase, layer_count)
        (self.attention, self.submit, self.merge, self.abort) = (
            attention,
            submit_ffn,
            merge,
            on_error,
        )

    def run(self, states, *, phase, step_index):
        if phase != self.phase or len(states) != self.microbatch_count:
            raise ValueError("local wavefront profile changed")
        backend = self.backend
        backend.phase = phase
        if hasattr(backend, "begin_phase"):
            backend.begin_phase(phase)
        states = list(states)
        outputs = [None] * self.microbatch_count

        def attention(mb, layer):
            backend.microbatch = mb
            return self.attention(mb, layer, states[mb])

        def submit(mb, layer, output):
            outputs[mb] = output
            self.submit(mb, layer, output)

        def finish(mb, layer):
            result = backend.coordinator.clients[mb].complete()
            states[mb] = self.merge(mb, layer, states[mb], outputs[mb], result)
            outputs[mb] = None

        try:
            if self.microbatch_count == 2:
                submit(0, 0, attention(0, 0))
                for layer in range(self.layers):
                    submit(1, layer, attention(1, layer))
                    finish(0, layer)
                    if layer + 1 < self.layers:
                        submit(0, layer + 1, attention(0, layer + 1))
                    finish(1, layer)
            else:
                last = self.microbatch_count - 1
                for mb in range(last):
                    submit(mb, 0, attention(mb, 0))
                for layer in range(self.layers):
                    submit(last, layer, attention(last, layer))
                    for mb in range(last):
                        finish(mb, layer)
                        if layer + 1 < self.layers:
                            submit(mb, layer + 1, attention(mb, layer + 1))
                    finish(last, layer)
            return PipelineRunResult(tuple(states))
        except BaseException:
            self.abort()
            raise
