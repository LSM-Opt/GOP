# Third-party notices for LongBench evaluation

This directory adapts LongBench v1 task prompts, generation limits, metrics, and
evaluation conventions from the following repositories. The RBLN orchestration,
input validation, resumability, and comparison code were added for this project.
The notices below apply to the adapted upstream portions. Dataset records are
downloaded separately and remain subject to their original dataset terms.

## AoH

- Repository: <https://github.com/ernie-research/AoH>
- Reference revision: `5a0085dd94c698bafcb15c6e1fc60a1bf7c5291c`
- Referenced files: `eval/results/config/dataset2prompt.json`,
  `eval/results/config/dataset2maxlen.json`, `eval/results/metrics.py`,
  `eval/results/evaluate.py`, and `eval/results/run_longbench.py`.
- License source:
  <https://github.com/ernie-research/AoH/blob/5a0085dd94c698bafcb15c6e1fc60a1bf7c5291c/LICENSE>

```text
MIT License

Copyright (c) 2026 AoH Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## LongBench

- Repository: <https://github.com/THUDM/LongBench>
- Referenced files: `LongBench/metrics.py` and `LongBench/eval.py`, at revision
  `2e00731f8d0bff23dc4325161044d0ed8af94c1e`. The AoH revision above contains its adapted metric implementation.
- License source: <https://github.com/THUDM/LongBench/blob/main/LICENSE>

```text
MIT License

Copyright (c) 2023 THU-KEG & Zhipu AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
