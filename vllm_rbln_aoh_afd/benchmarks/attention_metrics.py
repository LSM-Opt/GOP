import contextlib
import inspect
import math
import sys
from statistics import median


class RequestRecorder:
    def __init__(self, rebel, tracker):
        self.rebel = rebel
        self.tracker = tracker
        self.active = None

    def __enter__(self):
        self.original_capture = self.rebel.capture_reports
        self.original_methods = {
            phase: getattr(self.tracker, "record_" + phase)
            for phase in ("prefill", "decode")
        }
        self.rebel.capture_reports = self.capture
        for phase, method in self.original_methods.items():
            setattr(self.tracker, "record_" + phase, self.intercept(method, phase))
        return self

    def __exit__(self, *exception):
        self.rebel.capture_reports = self.original_capture
        for phase, method in self.original_methods.items():
            setattr(self.tracker, "record_" + phase, method)

    def capture(self):
        caller = sys._getframe(1).f_code.co_name

        @contextlib.contextmanager
        def context():
            with self.original_capture() as reports:
                yield reports
            if self.active is not None:
                self.active["captures"].append({
                    "caller": caller,
                    "reports": [{
                        key: report[key]
                        for key in ("total_device", "total_host", "total_ccl")
                        if isinstance(report.get(key), (int, float))
                    } for report in reports or []],
                })

        return context()

    def intercept(self, method, phase):
        signature = inspect.signature(method)

        def record(tracker, *args, **kwargs):
            result = method(tracker, *args, **kwargs)
            if self.active is not None:
                bound = signature.bind(tracker, *args, **kwargs)
                bound.apply_defaults()
                self.active["steps"].append({
                    "tracker": tracker.name,
                    "phase": phase,
                    **{key: bound.arguments[key] for key in (
                        "latency", "token_count", "host_time", "device_time", "ccl_time"
                    )},
                })
            return result

        return record


def strict_sum(rows, key):
    values = [row.get(key) for row in rows]
    return sum(values) if values and all(v is not None for v in values) else None


def summarize_request(row, chunk_size, output_tokens):
    problems = []
    phases = {}
    for tracker in ("MODEL", "SAMPLER"):
        for phase in ("prefill", "decode"):
            steps = [s for s in row["steps"]
                     if s["tracker"] == tracker and s["phase"] == phase]
            result = {"steps": len(steps), "tokens": sum(s["token_count"] for s in steps)}
            for key, field, scale in (
                ("wall", "latency", 1000),
                ("device", "device_time", 0.001),
                ("host", "host_time", 0.001),
                ("ccl", "ccl_time", 0.001),
            ):
                value = strict_sum(steps, field)
                result[key + "_total_ms"] = value * scale if value is not None else None
                result[key + "_mean_ms"] = (
                    value * scale / len(steps) if value is not None else None
                )
                if key in ("device", "host") and value is None:
                    problems.append(f"{tracker} {phase}: missing {key} timer")
            phases[tracker.lower() + "_" + phase] = result
    for name, actual, expected in (
        ("output tokens", row["output_tokens"], output_tokens),
        ("prefill steps", phases["model_prefill"]["steps"],
         math.ceil(row["input_tokens"] / chunk_size)),
        ("prefill tokens", phases["model_prefill"]["tokens"], row["input_tokens"]),
        ("decode steps", phases["model_decode"]["steps"], output_tokens - 1),
        ("decode tokens", phases["model_decode"]["tokens"], output_tokens - 1),
        ("sampler prefill steps", phases["sampler_prefill"]["steps"], 1),
        ("sampler decode steps", phases["sampler_decode"]["steps"], output_tokens - 1),
    ):
        if actual != expected:
            problems.append(f"{name}: {actual}, expected {expected}")
    consistency = {}
    for caller, tracker in (("execute_model", "MODEL"), ("_sample", "SAMPLER")):
        steps = [s for s in row["steps"] if s["tracker"] == tracker]
        captures = [c for c in row["captures"] if c["caller"] == caller]
        reports = [r for c in captures for r in c["reports"]]
        values = {"captures": len(captures), "steps": len(steps)}
        if len(captures) != len(steps):
            problems.append(f"{caller}: runtime capture/step count mismatch")
        for key in ("device", "host", "ccl"):
            recorded = strict_sum(steps, key + "_time")
            native = strict_sum(reports, "total_" + key)
            values[key + "_us"] = {"recorded": recorded, "runtime": native}
            if key in ("device", "host") and native is None:
                problems.append(f"{caller}: missing native {key} timer")
            if recorded is not None and native is not None and abs(recorded - native) > 0.01:
                problems.append(f"{caller}: {key} runtime/tracker totals differ")
        consistency[tracker.lower()] = values
    model_wall = sum(phases["model_" + p]["wall_total_ms"] or 0
                     for p in ("prefill", "decode"))
    sampler_wall = sum(phases["sampler_" + p]["wall_total_ms"] or 0
                       for p in ("prefill", "decode"))
    remainder = row["wall_seconds"] * 1000 - model_wall - sampler_wall
    if remainder < -0.01:
        problems.append("negative request time outside model and sampler")
    return {
        "request_wall_seconds": row["wall_seconds"],
        "model_prefill_seconds": (
            phases["model_prefill"]["device_total_ms"] / 1000
            if phases["model_prefill"]["device_total_ms"] is not None else None
        ),
        "model_decode_ms_per_token": phases["model_decode"]["device_mean_ms"],
        "other_wall_ms": remainder,
        "phases": phases,
        "runtime_consistency": consistency,
        "problems": problems,
    }


def summarize_repeats(rows):
    result = {}
    for length in sorted({r["input_tokens"] for r in rows}):
        selected = [r for r in rows if r["input_tokens"] == length]
        group = {"samples": len(selected)}
        for field in ("request_wall_seconds", "model_prefill_seconds", "model_decode_ms_per_token"):
            values = [r["metrics"][field] for r in selected]
            complete = all(v is not None for v in values)
            group[field] = {
                "median": median(values) if complete else None,
                "min": min(values) if complete else None,
                "max": max(values) if complete else None,
                "values": values,
            }
        group["problems"] = [p for r in selected for p in r["metrics"]["problems"]]
        result[str(length)] = group
    return result
