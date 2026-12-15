# 赖俊浩（D） · 文档与复跑交接卡

> 交付日期：2026-12-15

---

- **交付物**：`README.md`（4.5 干净环境真实输出 + 6.2 三问输入输出示例）、`docs/测试记录.md`（+ 本交接卡）
- **干净环境复跑结论**：通过；环境：Windows 11 专业版（10.0.22621）+ Python 3.13.5；新 venv 路径：`C:\Users\Bieaz\Desktop\LaborLaw-Cited-clean\LaborLaw-Cited\.venv`；安装耗时约 2 分钟；`pytest -q` 结果：**164 passed in 11.71s**，`[3.8] clear top3 命中率：8/8 = 100%`
- **README 需要补充 / 修改的地方**：照 README 4.1–4.4 走通、未踩到卡点。仅一条可选提示：4.2 的 `source .venv/Scripts/activate` 适用于 Git Bash / macOS；Windows PowerShell 请用 `.venv\Scripts\Activate.ps1`，或按 4.2 末尾直接调用 `.venv\Scripts\python.exe -m ...`（本次即采用后者，全程未激活，4.2/4.4 已有对应说明）；建议保留这不激活的等价写法。
- **复跑发现的问题**：无（4 条手工验证全部通过：① 试用期问题带 `LCL-19` 与真实链接；② 经济补偿调用 `calc_severance(monthly_wage=8000, years=3)` → 24000 元并带 `LCL-47`；③ 第 999 条走规则层拒答、不调模型；④ 空输入不崩溃）
- **演示讲稿覆盖情况**：草稿已完成（四人时间段 0:00–5:00，讲稿人：关俊文（A）、王子豪（B）、朱丰坤（C）、赖俊浩（D）），本次暂不提交；演示与答辩大纲（6.5）由关俊文（A）负责，时间轴与讲稿一致
- **签名 / 日期**：赖俊浩（D）　/　2026-12-15
