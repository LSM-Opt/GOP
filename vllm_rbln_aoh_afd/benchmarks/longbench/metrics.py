# Copyright 2023 THUDM. All rights reserved.

# SPDX-License-Identifier: MIT


# Adapted from THUDM/LongBench and ernie-research/AoH; see THIRD_PARTY_LICENSES.md.

from __future__ import annotations

import difflib
import importlib
import re
import string
from collections import Counter
from functools import cache, lru_cache
from typing import Any

_INSTALL_COMMAND = "python3 -m pip install -r benchmarks/longbench/requirements.txt"
_FIRST_LINE_TASKS = frozenset({"trec", "triviaqa", "samsum", "lsht"})
_ZH_PUNCTUATION = (
    "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》"
    "「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
)


@cache
def _dependency(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(
            f"LongBench metric dependency {module!r} is unavailable. "
            f"Install the benchmark requirements in the execution environment: "
            f"{_INSTALL_COMMAND}"
        ) from exc


def normalize_answer(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def normalize_zh_answer(text: str) -> str:
    punctuation = string.punctuation + _ZH_PUNCTUATION
    text = "".join(ch for ch in text.lower() if ch not in punctuation)
    return "".join(text.split())


def _f1(prediction: list[str], ground_truth: list[str]) -> float:
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction)
    recall = num_same / len(ground_truth)
    return 2 * precision * recall / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str, **_: Any) -> float:
    return _f1(
        normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    )


def qa_f1_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    jieba = _dependency("jieba")
    prediction_tokens = [
        normalize_zh_answer(token) for token in jieba.cut(prediction, cut_all=False)
    ]
    ground_truth_tokens = [
        normalize_zh_answer(token) for token in jieba.cut(ground_truth, cut_all=False)
    ]
    return _f1(
        [token for token in prediction_tokens if token],
        [token for token in ground_truth_tokens if token],
    )


@lru_cache(maxsize=1)
def _rouge() -> Any:
    return _dependency("rouge").Rouge()


def rouge_score(prediction: str, ground_truth: str, **_: Any) -> float:
    rouge = _rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except (ValueError, RecursionError):

        return 0.0
    return float(scores["rouge-l"]["f"])


def rouge_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    jieba = _dependency("jieba")
    prediction = " ".join(jieba.cut(prediction, cut_all=False))
    ground_truth = " ".join(jieba.cut(ground_truth, cut_all=False))
    return rouge_score(prediction, ground_truth)


def classification_score(
    prediction: str, ground_truth: str, *, all_classes: list[str], **_: Any
) -> float:
    matches = [class_name for class_name in all_classes if class_name in prediction]

    for match_term in matches:
        if match_term in ground_truth and match_term != ground_truth:
            matches.remove(match_term)
    return 1.0 / len(matches) if ground_truth in matches else 0.0


def count_score(prediction: str, ground_truth: str, **_: Any) -> float:
    numbers = re.findall(r"\d+", prediction)
    return numbers.count(str(ground_truth)) / len(numbers) if numbers else 0.0


def retrieval_score(prediction: str, ground_truth: str, **_: Any) -> float:
    matches = re.findall(r"Paragraph (\d+)", ground_truth)
    if not matches:
        raise ValueError(
            f"Invalid English paragraph retrieval answer: {ground_truth!r}"
        )
    return count_score(prediction, matches[0])


def retrieval_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    matches = re.findall(r"段落(\d+)", ground_truth)
    if not matches:
        raise ValueError(
            f"Invalid Chinese paragraph retrieval answer: {ground_truth!r}"
        )
    return count_score(prediction, matches[0])


def code_sim_score(prediction: str, ground_truth: str, **_: Any) -> float:
    utils = _dependency("fuzzywuzzy.utils")
    selected_line = ""
    for line in prediction.lstrip("\n").split("\n"):
        if "`" not in line and "#" not in line and "//" not in line:
            selected_line = line
            break
    if selected_line == ground_truth:
        return 1.0
    if not selected_line or not ground_truth:
        return 0.0
    ratio = difflib.SequenceMatcher(None, selected_line, ground_truth).ratio()
    return utils.intr(100 * ratio) / 100


TASK_METRICS = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_count": count_score,
    "passage_retrieval_en": retrieval_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


def validate_metric_dependencies(tasks: list[str]) -> None:
    unknown = sorted(set(tasks) - TASK_METRICS.keys())
    if unknown:
        raise ValueError(f"Unknown LongBench tasks: {', '.join(unknown)}")
    metrics = {TASK_METRICS[task] for task in tasks}
    if metrics & {qa_f1_zh_score, rouge_zh_score}:
        _dependency("jieba")
    if metrics & {rouge_score, rouge_zh_score}:
        _rouge()
    if code_sim_score in metrics:
        _dependency("fuzzywuzzy.utils")


def score_prediction(
    task: str,
    prediction: str,
    answers: list[str],
    all_classes: list[str] | None = None,
) -> float:

    if task not in TASK_METRICS:
        raise ValueError(f"Unknown LongBench task: {task!r}")
    if not isinstance(prediction, str):
        raise ValueError("LongBench prediction must be a string")
    if (
        not isinstance(answers, list)
        or not answers
        or any(not isinstance(answer, str) for answer in answers)
    ):
        raise ValueError("LongBench answers must be a nonempty list of strings")
    metric = TASK_METRICS[task]
    if metric is classification_score and (
        not isinstance(all_classes, list)
        or not all_classes
        or any(not isinstance(label, str) or not label for label in all_classes)
    ):
        raise ValueError(f"LongBench task {task!r} requires nonempty all_classes")
    if task in _FIRST_LINE_TASKS:
        prediction = prediction.lstrip("\n").split("\n")[0]
    return max(
        metric(prediction, answer, all_classes=all_classes) for answer in answers
    )
