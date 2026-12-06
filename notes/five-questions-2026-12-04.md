# 五问：vllm-serving-card（2026-12-04） <!-- 来源: 用户任务 m00001 指定产物名与日期 -->

题面唯一载体：`.agent-memory/prompts/five-questions.md`；骨架：`gsm8k-self-evolve/notes/five-questions-2026-12-04.md`；机器层基线：`.agent-memory/five-questions/vllm-serving-card.md`（基线自述 `auto`，不得冒充 `full`，来源：三文件路径）。本轮**只审不改**：不动源码/数据/配置，不 commit、不 push（来源：用户任务 m00001 硬约束）。

底物：`git -C vllm-serving-card rev-parse HEAD` → `160418b46c87a8d83230f30d8e2b647b4032d3fd`，`git -C vllm-serving-card log -1 --oneline` → `160418b chore: ignore __pycache__ (eval/ runner generates it)`，`git -C vllm-serving-card status --porcelain | wc -l` → `0`（命令输出）。全仓非 `.git` 文件 `48` 个（`find vllm-serving-card -type f -not -path '*/.git/*' | wc -l` 输出）；源码 `502` 行 Python + `54` 行 shell（`find . -name '*.py' -not -path './.git/*' -print0 | xargs -0 wc -l | tail -1` 与同形 `*.sh` 命令输出），与机器层基线 `556` 行一致（`.agent-memory/five-questions/vllm-serving-card.md:5-6`）。

## 1. 把这段代码的性能提升 100 倍 <!-- 来源: .agent-memory/prompts/five-questions.md:29 -->

**裁决：不采纳（本轮只审不改，实测代码性能提升 `0` 倍；已落盘的配置层最高实测 `26.76×`，仍低于题面 `100×` 目标）。** 证据：`git -C vllm-serving-card status --porcelain | wc -l` → `0`（命令输出，未改代码）；比值 `c16_eager/c1_eager=13.08`、`cg_c16/c1_eager=26.76`、`cg_c16/eager_c16=2.05`（`python3 - <<'PY'` 从 `results/bench-c1.json`、`results/bench-c16.json`、`results/bench-cg-c16.json` 的 `output_throughput` 现算输出）；题面目标 `100×` 见 `.agent-memory/prompts/five-questions.md:29`。

- 代码管线基线：`/usr/bin/time -f 'wall=%e s user=%U sys=%S maxrss=%M KB' nice -n 10 timeout 120 python3 parse_results.py --selftest` → `SELFTEST PASS: 7/7 通过`，`wall=0.06 s user=0.05 sys=0.01 maxrss=15516 KB`（命令输出）；`python3 eval/run_cases.py` → `20/20 cases passed`，`wall=0.09 s user=0.06 sys=0.01 maxrss=16200 KB`（`/usr/bin/time` + 命令输出）。`0.06 s / 100 = 0.6 ms`（由前述 `wall=0.06 s` 与题面 `100×` 相除，题面 `.agent-memory/prompts/five-questions.md:29`），低于解释器与标准库导入成本，代码路径上 `100×` 不成立。
- profile 瓶颈（不是猜测）：`nice -n 10 timeout 120 python3 -m cProfile -s cumulative parse_results.py --selftest` → `18998 function calls (18350 primitive calls) in 0.073 seconds`；`<frozen importlib._bootstrap>:1349(_find_and_load)` 累计 `0.062 s`，`parse_results.py:117(selftest)` 累计 `0.029 s`，`parse_results.py:30(read_power)` 累计 `0.028 s`，`{built-in method strptime}` 累计 `0.017 s`（cProfile 输出）。profile 本身有开销，绝对耗时只用直跑的 `0.06 s` / `0.09 s`，此处只取占比。
- 服务配置基线（已有落盘证据，不是本轮优化）：`README.md:3-8` 给出 c=1→c=16 eager 输出吞吐 `19.99 → 261.41 tok/s`（`13.1×`）、CUDA graph 在 c=1/4/16 再 `×4.0/×3.4/×2.1`，`README.md:51-53` 与 `README.md:76-78` 为原表，`results/bench-c1.json`、`results/bench-c16.json`、`results/bench-cg-c16.json` 为原始载体（文件路径）。跨档现算 `cg_c16/c1_eager=26.76`（命令输出），不足题面 `100×`（`.agent-memory/prompts/five-questions.md:29`）。
- 剩余瓶颈有硬件依据：`README.md:90-91` 记录 graph capture 把 KV cache 从 `15,232` 压到 `8,304 tokens`，`README.md:93-96` 记录 `--gpu-memory-utilization 0.95` + graph 在 `6GB` 卡上 OOM（来源：`README.md:90-96` 与 `results/environment.txt`）。不写未测量的优化收益。

## 2. 删掉一半代码，同时保留所有功能 <!-- 来源: .agent-memory/prompts/five-questions.md:33 -->

**裁决：不采纳（可证安全删除量为 `0` 行；删一半会破坏现有验收门禁）。** 证据：`find . -type f -name '*.py' -not -path './.git/*' -print0 | xargs -0 wc -l | tail -1` → `502 total`，同形 `*.sh` → `54 total`，合计 `556` 行（命令输出；`.agent-memory/five-questions/vllm-serving-card.md:5-6` 同值）；目标「一半」即 `278` 行（由 `556 / 2` 算术得出，来源为前述 `wc -l` 输出与题面 `.agent-memory/prompts/five-questions.md:33`）。未删任何行，`git -C vllm-serving-card status --porcelain | wc -l` → `0`（命令输出）。

- 功能保全判据：`nice -n 10 timeout 120 python3 eval/run_cases.py` → `20/20 cases passed` / `EVAL_EXIT=0`；`nice -n 10 timeout 120 python3 eval/run_cases.py --selftest` → `19/20 cases passed` 且 `SELFTEST_EXIT=0`（命令输出）；`nice -n 10 timeout 120 make eval` → `20/20 cases passed` + `SELFTEST PASS: 7/7 通过` / `MAKE_EXIT=0`（命令输出）。`Makefile:6-8` 把 `run_cases.py` 与 `parse_results.py --selftest` 串成验收，`.github/workflows/bench-lint.yml:20-21` 也直接调用 `--selftest`（路径来源），删自检即红。
- 死符号扫描：`python3 - <<'PY'` 用 `ast` 扫 `parse_results.py`、`analyze_slo.py`、`eval/run_cases.py` → `FILES=3 DEFS=14 ZERO_NAME_USE=0`（命令输出）；定义为函数/类，引用为 `ast.Name(Load)`，未发现一次都未被引用的定义。
- 重复/证据载体：`results/bench-c16-3rd-1.json`、`results/bench-c16-3rd-2.json`、`results/bench-c16-3rd-3.json` 看似重复，但 `eval/cases.jsonl:14` 用 `c16-3rd-analysis.json` 的 `318.45` 做噪音地板判据（路径来源 + `EVAL_EXIT=0` 输出），不是冗余副本；`README.md:15-17` 的 doc 判据也被 `eval/cases.jsonl:15-17` 锁定（路径来源）。删它们会让 `20/20` 变红（命令输出）。
- 结论：本仓没有「删一半且测试全绿」的合法来源；任何靠删测试、删错误分支、删证据文件凑数都违反 `.agent-memory/prompts/five-questions.md:34-36`，判作废。

## 3. 找出所有潜在的边界条件和逻辑漏洞 <!-- 来源: .agent-memory/prompts/five-questions.md:37 -->

**裁决：采纳（按六类枚举；发现 `4` 条可复现真漏洞，本轮只审不改，全部进待办）。** 「所有」不可证，故只报可复现项与已查判据（方法依据 `.agent-memory/prompts/five-questions.md:37-40`）。真漏洞数 `4` = 下述 3.1–3.4（来源：各条复现命令输出）。

### 3.1 主路径 glob 把带后缀的结果文件当并发数解析 → 崩溃 <!-- 来源: parse_results.py:201-202；复现输出 PARSE_EXIT=1 -->

- `path:line`：`parse_results.py:201-202` 用 `RES.glob("bench-c[0-9]*.json")` + `int(p.stem.removeprefix("bench-c"))`。
- 复现：`cd vllm-serving-card && nice -n 10 timeout 120 python3 parse_results.py` → `ValueError: invalid literal for int() with base 10: '16-3rd-3'`，`PARSE_EXIT=1`（命令输出）；分支枚举显示 `bench-c16-3rd-1.json`、`bench-c16-3rd-2.json`、`bench-c16-3rd-3.json`、`bench-c16-rerun.json` 均落入 glob 并解析失败（`python3 - <<'PY'` 输出）。
- 影响：`README.md:11` 与 `README.md:34` 承诺 `python3 parse_results.py` 可复算，实际主路径不可用；`.github/workflows/bench-lint.yml:21` 只跑 `--selftest`，没抓到（路径来源 + `PARSE_EXIT=1` 输出）。
- 修法：显式 manifest 白名单 + 正则 `^bench-c(\d+)\.json$` 过滤后再取数字，非匹配文件进「额外证据」不进主表；验证：注入一个 `bench-c16-rerun.json` 形态文件后 `python3 parse_results.py` 仍 `exit 0` 且只输出 `6` 行（`.github/workflows/bench-lint.yml:28` 的期望 `6` 行，路径来源）。
- 不修原因：本轮只审不改（用户任务 m00001 硬约束）。

### 3.2 bench 失败时后台功率采样器泄漏 <!-- 来源: bench_tiers.sh:24-49；隔离复现 ALIVE=yes -->

- `path:line`：`bench_tiers.sh:26-28` 启动 `nvidia-smi -l 1` 后台采样，`bench_tiers.sh:29-48` 的 vLLM 命令在 `set -euo pipefail` 下失败即退出，`bench_tiers.sh:49-50` 的 `kill/wait` 永远不执行。
- 复现：把脚本复制到 `/tmp/fq-vllm-leak-probe-20261204/repo/bench_tiers.sh`，用固定路径的假 `vllm`（`exit 1`）、假 `nvidia-smi`（`while :; do sleep 1; done`）、假 `curl` 隔离运行 → `RUN_EXIT=1`、`SAMPLER_PID=2499018`、`ALIVE=yes`，日志停在 `=== concurrency=1 ===`（命令输出；探针目录已清理，`AFTER_KILL=dead`、`CLEANED` 输出）。该探针不触碰项目目录，验证方式满足 AGENTS.md 第 38 条「探测与被测作业隔离」。
- 影响：失败轮次留下无限 `nvidia-smi -l 1` 进程，持续采 GPU、占资源，违背机器资源红线（AGENTS.local.md 第 二十二条）。
- 修法：`trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT INT TERM`，并把 `SAMPLER_PID` 初始化为空；验证：同一假失败探针重跑后 `ALIVE=no`。
- 不修原因：本轮只审不改（用户任务 m00001 硬约束）。

### 3.3 评测 runner 未捕获 `SystemExit`，单条 case 可越权终止进程 <!-- 来源: eval/run_cases.py:88-97；复现 code=9 -->

- `path:line`：`eval/run_cases.py:90` 执行题库里的 `verify`，`eval/run_cases.py:94-97` 只 `except Exception`，而 `SystemExit` 继承 `BaseException`。
- 复现：`python3 - <<'PY'` 调 `run_cases.run_case({'mode':'expr','verify':'raise SystemExit(9)',...})` → `SYSTEMEXIT: propagated code= 9`（命令输出）；正常 case 失败应走 `eval/run_cases.py:96-98` 返回 `False` 并汇总失败 axis。
- 影响：题库文件被误改或注入 `sys.exit()` 时，整个验收进程以任意码退出，绕过 `exit 1` + `failed_by_axis` 归因（`eval/run_cases.py:133-156` 的路径口径）。
- 修法：`except (Exception, SystemExit) as exc` 但排除 `KeyboardInterrupt`，并在 detail 里标注 `SystemExit`；验证：同一复现输入返回 `(False, 'raised SystemExit')`，`run_cases.py` 不退出，完整题库仍 `20/20`。
- 不修原因：本轮只审不改（用户任务 m00001 硬约束）。

### 3.4 零输出吞吐触发裸 `ZeroDivisionError` 而非 fail-closed <!-- 来源: parse_results.py:74-80；复现 ZeroDivisionError -->

- `path:line`：`parse_results.py:78` 的 `gpu_s_per_1m = 1e6 / out_tps` 未校验 `out_tps > 0`；`parse_results.py:20-25` 的 `REQUIRED` 只查字段存在，不查数值范围。
- 复现：`python3 - <<'PY'` 调 `parse_results.compute_row({... 'output_throughput':0.0 ...}, {'power_mean_w':50.0})` → `ZERO_TPS: ZeroDivisionError float division by zero`（命令输出）。本地 `eval/cases.jsonl:18-20` 只断言 `KeyError/TypeError/ValueError` 三类异常输出（`eval/run_cases.py` 输出 `p018–p020 PASS`），未覆盖这一支。
- 影响：故障档（请求全失败但 p99 非零）会让整张卡片生成失败，且错误信息不指向字段，破坏 `parse_results.py:4` 声明的「缺字段直接报错退出（不猜、不补）」的可诊断性。
- 修法：`validate_required` 增加正数校验，`out_tps <= 0` 抛带字段名的 `SystemExit`/`ValueError`；验证：`output_throughput=0` 返回明确字段错误，现有 `20/20` 不回退。
- 不修原因：本轮只审不改（用户任务 m00001 硬约束）。

**六类枚举（按输入域 / 并发 / 失败注入 / 资源上限 / 时序 / 权限，来源：`.agent-memory/prompts/five-questions.md:37-39`）：**

| 类别 | 查了什么 | 结论（附判据） |
|---|---|---|
| 输入域 | 文件名解析、吞吐范围、`SystemExit` 注入 | 命中 3.1 / 3.3 / 3.4（复现命令输出）；`PARSE_EXIT=1`、`code= 9`、`ZeroDivisionError` 均为实测 |
| 并发 | Python 层共享状态、shell 采样器生命周期 | Python 无 `threading`/`multiprocessing`/`asyncio`（`grep -nE 'threading|multiprocessing|asyncio|sudo|chmod|rm -rf' parse_results.py analyze_slo.py eval/run_cases.py bench_tiers.sh` → `NO_HITS`，命令输出）；shell 命中 3.2 的进程泄漏 |
| 失败注入 | bench 命令失败、题库 verify 抛异常、零数据 | 命中 3.2 / 3.3 / 3.4；`RUN_EXIT=1`、`code= 9`、`ZeroDivisionError` 为命令输出 |
| 资源上限 | 功率样本下限、采样器进程、文件规模 | `parse_results.py:51-52` 要求窗口样本 `3` 条，`results/card.json` 的 c=16 窗口为 `23` 条（`python3 - <<'PY'` 读卡输出）；3.2 证明失败路径可无限留进程 |
| 时序 | bench 日期减 duration 的窗口切分、1 Hz 采样对齐 | `parse_results.py:214-218` 用 `date - duration .. date` 闭区间切窗，`README.md:108-114` 记录 `308 / 85 / 23` 个样本与 duration `307.4 / 85.7 / 23.5 s` 对齐（路径来源）；本轮未发现新增错位 |
| 权限 | root/提权/系统路径写入、题库 `exec` 信任面 | `grep -nE 'sudo|chmod|rm -rf' ...` → `NO_HITS`（命令输出）；`eval/run_cases.py:90` 的 `exec` 仅跑仓库内 `eval/cases.jsonl`，CI 工作流未执行该文件（`.github/workflows/bench-lint.yml:20-36`），无新增提权路径 |

## 4. 假设你有无限时间，重新审视整个技术方案 <!-- 来源: .agent-memory/prompts/five-questions.md:41 -->

**裁决：采纳 1 条真该改的方向（把「文件名当 schema」换成显式 manifest + 主路径纳入 CI），不采纳整体重写。** 证据如下。

- 当前方案最贵的决定：用 glob 隐式收集结果文件、把文件名后缀当并发数字（`parse_results.py:201-204`）。代价就是 3.1：`python3 parse_results.py` → `PARSE_EXIT=1`（命令输出），而 `README.md:11,34` 承诺这条命令可复算（路径来源）；更隐蔽的代价是 CI 只跑 `parse_results.py --selftest`，主路径长期无人守（`.github/workflows/bench-lint.yml:20-36`）。
- 如果今天重做：新增 `results/manifest.json` 显式列出主表要用的 `bench-c{1,4,16}.json` 与 `bench-cg-c{1,4,16}.json`、schema 版本、功率 CSV 映射；`parse_results.py` 只读 manifest 并支持 `--out` 写到临时路径，原始复测文件作为「额外证据」保留但不进主表；CI 同时跑 `make eval` 与主路径 dry-run。这不是推翻卡片结论，只改「哪些文件进入计算」的契约。
- 迁移成本与回滚点：影响面为 `parse_results.py` 的 `257` 行（其中入口 `main()` 在 `parse_results.py:200-253`）、`.github/workflows/bench-lint.yml` 的 `37` 行、全仓 `48` 个文件（分别来自 `wc -l`、路径行号与 `find ... | wc -l` 输出）；人力与墙钟**未测量**，不写估算数字。回滚点为 HEAD `160418b46c87a8d83230f30d8e2b647b4032d3fd` 与当前 `results/card.json`（`git rev-parse HEAD` 输出；`git status --porcelain | wc -l` → `0`，命令输出，本轮未改）。
- 真该改 vs 更优雅：真该改 = manifest + 3.1–3.4 的四个可复现缺陷 + CI 主路径；只更优雅 = 把 `README.md`、`docs/blog-serving-card.md`、`docs/interview-walkthrough.md` 合成一份大文档，会破坏 `eval/cases.jsonl:15-17` 的 doc 判据（`EVAL_EXIT=0` 输出），不采纳。
- 交叉检查：方案层只改变文件选择，不改变 `results/bench-*.json` 的实测吞吐，故第 1 条的 `26.76×` 配置层比值仍成立（命令输出）；第 2 条的「删一半」仍不成立，因为 `502 + 54 = 556` 行里 `ZERO_NAME_USE=0`（`wc -l` 与 AST 扫描输出），且验收门禁依赖全部 `20/20` case（`EVAL_EXIT=0` 输出）。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍 <!-- 来源: .agent-memory/prompts/five-questions.md:45 -->

**裁决：采纳（只列 `3` 项有判据的差距；本轮只审不改，改动进待办）。** 差距数 `3` = 下表行数（来源：本表）。

| # | 现状证据（`path:line` / 命令输出） | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `.github/workflows/bench-lint.yml:20-36` 只跑 `parse_results.py --selftest` 与 card.json 结构断言；`MAKE_EXIT=0`、`EVAL_EXIT=0` 但 `PARSE_EXIT=1`（命令输出） | 验收门禁没跑主路径和 `make eval`，3.1 在 CI 全绿时仍可发生 | 加 `make eval` 与主路径 dry-run（`--out` 到临时路径）两步；触发路径补 `eval/cases.jsonl`、`bench_tiers.sh`（`.github/workflows/bench-lint.yml:8` 当前 paths 列表） | 注入带后缀的 `bench-c*-*.json` 后 CI 必须红；撤回注入后 `make eval` → `20/20`、`python3 parse_results.py` → `exit 0` |
| 5.2 | `README.md:11`、`README.md:34` 写 `python3 parse_results.py` 出表，实际 `ValueError: invalid literal for int() with base 10: '16-3rd-3'`、`PARSE_EXIT=1`（命令输出） | 复现脚本与文档承诺不一致，用户按 README 第一步就断 | 先用 manifest 修 3.1，再在 README 写明复测文件和主表的边界（路径来源） | 裸克隆后按 README 命令可得到 `card.json -> results/card.json` 且 `6` 行（`.github/workflows/bench-lint.yml:28` 的期望行数） |
| 5.3 | `bench_tiers.sh:26-28` 起采样器，`bench_tiers.sh:49-50` 才回收；隔离假失败探针输出 `RUN_EXIT=1`、`ALIVE=yes`（命令输出） | 失败/中断路径无 `trap`，留下无限采样进程，违反机器资源红线（AGENTS.local.md 第 二十二条） | 用 `trap ... EXIT INT TERM` 统一回收，并在启动前清空 `SAMPLER_PID` | 同一假失败探针重跑后 `ALIVE=no`；成功路径仍能产出 `bench-c1.json` 与 `power-c1.csv` 的等价载体（`bench_tiers.sh:47-48` 路径） |

不属于本轮的其他观察：`cloc` 未安装（`command -v cloc` → `cloc absent`，命令输出），故第 2 条用 `wc -l` 而非 `cloc`；`python3 -m pytest --version` → `pytest 7.4.4`（命令输出），本仓没有 pytest 测试文件（`find . -name 'test_*.py'` 无输出，命令结果），验收由自建 `eval/run_cases.py` 承担，不把「无 pytest」误报成「无测试」。远端 workflow 本次未 `workflow_dispatch`（`.github/workflows/bench-lint.yml:5-10` 的路径来源），不写远端 CI 实跑结论。

---

## 待办 / 未做 <!-- 来源: .agent-memory/prompts/five-questions.md:52-56 -->

- 五条裁决（逐条对应上文五节，来源：各节裁决行与 verifier 输出）：
  - 第 1 条 **不采纳**：代码性能实测提升 `0` 倍，配置层最高 `26.76×`，不足 `100×`（`git status` 为 `0` 与跨档比值命令输出；题面 `.agent-memory/prompts/five-questions.md:29`）。
  - 第 2 条 **不采纳**：可证安全删除 `0` 行，AST `DEFS=14 ZERO_NAME_USE=0`，`20/20` + `7/7` 验收依赖现有代码（`wc -l`、AST、`make eval` 输出）。
  - 第 3 条 **采纳但只审不改**：六类枚举命中 `4` 条真漏洞（3.1–3.4 复现输出）；未修，列入待办。
  - 第 4 条 **采纳方向**：改 manifest + CI 主路径，影响 `parse_results.py` 的 `257` 行与 workflow 的 `37` 行（`wc -l` 输出），回滚点 HEAD `160418b46c87a8d83230f30d8e2b647b4032d3fd`（`git rev-parse HEAD` 输出）。
  - 第 5 条 **采纳**：列 `3` 项有判据差距（5.1–5.3）；只审不改。
- 未做 / 做不到（来源：用户任务 m00001 硬约束与下列命令输出）：
  - 本轮不改源码/数据/配置、不 commit、不 push；`git -C vllm-serving-card status --porcelain | wc -l` → `0`（命令输出）。
  - 4 条真漏洞均未修：3.1 glob 崩溃、3.2 采样器泄漏、3.3 `SystemExit` 绕过、3.4 零吞吐裸异常（各节复现输出）。建议顺序：先 3.1 + 5.1（让主路径和 CI 可见），再 3.2、3.3、3.4。
  - 做不到 `100×`：代码基线 `wall=0.06 s`，`100×` 目标约 `0.6 ms`，低于导入成本（`/usr/bin/time` + cProfile 输出）；服务配置层已测最高 `26.76×`（跨档比值命令输出）。
  - 做不到「找出所有漏洞」的穷尽证明：六类已枚举，只报可复现项（方法边界 `.agent-memory/prompts/five-questions.md:37-40`）。
  - 资源护栏本轮 `python3 scripts/resource-guard.py --check` → `EXIT=0`，与任务描述的 `exit=1 预期`不符，仅记录不阻断（命令输出 + 用户任务 m00001）；`--once --json` → `"level":"ok"`、CPU Tctl `74.875°C`、可用内存 `4.02G`、GPU 利用 `7.0%`（命令输出）。
  - 远端 CI 实跑未触发、人力/墙钟迁移成本未测量，均不写为结论（`.github/workflows/bench-lint.yml:5-10` 与第 4 节说明）。
- 一句话总结：**先修 3.1 的主路径 glob 崩溃并把主路径纳入 CI，否则 README 承诺的复算第一步就是坏的，后续性能与瘦身结论都无从复核**（`PARSE_EXIT=1`、`README.md:11,34`、`.github/workflows/bench-lint.yml:20-36` 输出与路径来源）。

## verifier <!-- 来源: .agent-memory/prompts/five-questions.md:14-15 -->

命令均在 `vllm-serving-card` 内执行，重活统一 `nice -n 10`、单命令 `timeout` 不超过 `120s`（来源：用户任务 m00001 硬约束；命令原文如下）：

- `timeout 30s python3 scripts/resource-guard.py --check` → `EXIT=0`（命令输出）；`timeout 30s python3 scripts/resource-guard.py --once --json` → `"level":"ok"`、`"cpu_temp":74.875`、`"mem_avail_gb":4.02`、`"gpu_util":7.0`（命令输出）。
- `git rev-parse HEAD` → `160418b46c87a8d83230f30d8e2b647b4032d3fd`；`git log -1 --oneline` → `160418b chore: ignore __pycache__ (eval/ runner generates it)`；`git status --porcelain | wc -l` → `0`（命令输出）。
- `find . -type f -name '*.py' -not -path './.git/*' -print0 | xargs -0 wc -l | tail -1` → `502 total`；`find . -type f -name '*.sh' -not -path './.git/*' -print0 | xargs -0 wc -l | tail -1` → `54 total`；`find .. -type f -not -path '*/.git/*' | wc -l` → `48`（命令输出；末条从仓库父目录统计）。
- `nice -n 10 timeout 120 python3 eval/run_cases.py` → `20/20 cases passed`，`EVAL_EXIT=0`；`nice -n 10 timeout 120 python3 eval/run_cases.py --selftest` → `19/20 cases passed`，失败 `parse: 1 条 —— p001-parse-cost-c16`，`SELFTEST_EXIT=0`（命令输出）。
- `nice -n 10 timeout 120 make eval` → `20/20 cases passed` + `SELFTEST PASS: 7/7 通过`，`MAKE_EXIT=0`（命令输出）。
- `nice -n 10 timeout 120 python3 parse_results.py` → `ValueError: invalid literal for int() with base 10: '16-3rd-3'`，`PARSE_EXIT=1`（命令输出，复现 3.1）。
- `/usr/bin/time -f 'wall=%e s user=%U sys=%S maxrss=%M KB' nice -n 10 timeout 120 python3 parse_results.py --selftest` → `wall=0.06 s user=0.05 sys=0.01 maxrss=15516 KB`；同形 `python3 eval/run_cases.py` → `wall=0.09 s user=0.06 sys=0.01 maxrss=16200 KB`（命令输出）。
- `nice -n 10 timeout 120 python3 -m cProfile -s cumulative parse_results.py --selftest` → `18998 function calls (18350 primitive calls) in 0.073 seconds`；importlib 累计 `0.062 s`、`parse_results.py:117(selftest)` 累计 `0.029 s`、`parse_results.py:30(read_power)` 累计 `0.028 s`（cProfile 输出）。
- `python3 - <<'PY'`（AST 扫三份 Python）→ `FILES=3 DEFS=14 ZERO_NAME_USE=0`；`grep -nE 'threading|multiprocessing|asyncio|sudo|chmod|rm -rf' ...` → `NO_HITS`（命令输出）。
- `python3 - <<'PY'`（读 `results/bench-c1.json`、`results/bench-c16.json`、`results/bench-cg-c16.json` 的 `output_throughput`）→ `c16_eager/c1_eager=13.08`、`cg_c16/c1_eager=26.76`、`cg_c16/eager_c16=2.05`（命令输出）。
- 隔离探针（固定路径 `/tmp/fq-vllm-leak-probe-20261204`，假 `vllm` 失败 + 假 `nvidia-smi` 长循环）→ `RUN_EXIT=1`、`SAMPLER_PID=2499018`、`ALIVE=yes`；清理后 `AFTER_KILL=dead`、`CLEANED`（命令输出；探针未在仓库内落文件）。
- `python3 - <<'PY'` 直接调 `run_cases.run_case` 与 `parse_results.compute_row` → `SYSTEMEXIT: propagated code= 9`、`ZERO_TPS: ZeroDivisionError float division by zero`（命令输出，复现 3.3 / 3.4）。
