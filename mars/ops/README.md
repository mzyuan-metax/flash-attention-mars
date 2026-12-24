# mars/ops — 算子级测试与报告

本仓为**算子库**（FlashAttention-2 注意力 kernel + 四个融合算子子包）。

- 算子支持/不支持覆盖清单（四态）：[`../reports/ops-coverage.md`](../reports/ops-coverage.md)
  （覆盖率 **10/14 = 71%**，4 项不支持原因见清单）。
- 算子级测试报告：[`REPORT.md`](REPORT.md)。
- 可复现测试脚本：
  - 四子包融合算子冒烟：[`../tests/test_fa_subs.py`](../tests/test_fa_subs.py)（`tools/test_fa_subs.py` 同源副本）
  - 主注意力前反向梯度门禁：[`../tests/verify_grads.py`](../tests/verify_grads.py)
