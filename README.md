# 方形工业烟囱二维稳态导热与防酸结露设计

直接阅读 [6班6组课程报告.pdf](6班6组课程报告.pdf)。要看计算依据，先打开 [试验汇总](程序及数据文件/data/summary.json)，再按下表定位代码。

## 文件用途

| 位置 | 用途 |
| --- | --- |
| [报告Latex源代码](报告Latex源代码/) | report.tex、编译结果 report.pdf 和编译用的 figures/ |
| [程序及数据文件](程序及数据文件/README.md) | code/ 存放程序，data/ 存放 8 张 CSV 表和汇总文件，report/figures/ 存放 6 组 PDF、PNG 图 |
| 参考资料/ | 本地《传热学》教材，未纳入 Git |
| .venv/ | 本机 Python 环境，提交报告时无需打包 |

## 从报告找到代码

| 报告内容 | 对应函数 | 看什么 |
| --- | --- | --- |
| 第 3 节与第 4.1 节，图 1–2 | [solver.py](程序及数据文件/code/solver.py) 的 build_chimney_mesh、assemble_chimney | 取四分之一截面，按节点热平衡组装 A T = b |
| 第 4.3 节，图 3 | [exp1_verify.py](程序及数据文件/code/exp1_verify.py) 的 verify_smooth_solution、check_grid_independence | 方板有解析解，可直接算误差。烟囱用网格加密和外推检查角点温度与散热量 |
| 第 4.3 节，图 4 | compare_solvers | 用 SciPy 参考解检查真实误差，观察仅看相邻步差会怎样影响停机判断 |
| 第 4.4 节，图 5 | [exp2_design.py](程序及数据文件/code/exp2_design.py) 的 estimate_1d_wall、run_exp2、dew_region | 一维内壁估温 150.70 ℃，二维内壁角点只有 124.75 ℃，低于设定酸露点 135 ℃ |
| 第 4.4 节，图 6 | sweep_k1、g_k1 和 solver.py 中的 bisection、secant | 令角点温度减去 135 ℃ 等于零。在 0.01 m 网格和报告工况下，临界导热系数约为 0.9092 W/(m·K)，加密至 0.00125 m 后约为 0.8983 W/(m·K) |

## 在项目根目录复现

使用现有环境，在 PowerShell 中运行以下命令。结果写入 build/recheck/，可与报告配套数据对照。

```powershell
.\.venv\Scripts\python.exe .\程序及数据文件\code\run_all.py --output-dir .\build\recheck
```

省略 `--output-dir` 会更新程序目录内的同名数据与插图。求解耗时随机器负载变化。安装依赖及各表字段用途见[程序说明](程序及数据文件/README.md)。

## 更新报告

程序输出和 LaTeX 插图分开保存。需要更新报告时，先核对数据与正文表格，再把本次输出的 report/figures/ 中 6 张 PDF 复制到报告Latex源代码/figures/。在 report.tex 所在目录执行两次 `lualatex -interaction=nonstopmode report.tex`，检查 report.pdf 后再更新根目录提交版。程序不会自动改写正文数值。
