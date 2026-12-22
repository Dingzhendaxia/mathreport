# 方形工业烟囱二维稳态导热数值分析与防酸结露设计

本项目以单层耐火砖方形工业烟囱为例，采用二维稳态导热模型和顶点中心控制容积法计算温度场，比较线性求解方法并验证离散误差，再用二分法与割线法确定防酸结露所需的临界导热系数。基准工况下，10 mm 工作网格的内壁角点温度为 124.75 ℃，结露风险区占内壁周长的 5.62%。

## 文件说明

| 文件或目录 | 用途 |
| --- | --- |
| `6班6组课程报告.pdf` | 提交包内的 17 页课程报告，仓库对应文件为 [report.pdf](报告Latex源代码/report.pdf) |
| `报告Latex源代码/report.tex` | 报告 LaTeX 源码，编译生成 `report.pdf` |
| `报告Latex源代码/figures/` | 报告引用的 6 张 PDF 插图，依次为几何计算域、典型控制容积、收敛性、求解器对比、温度场与梯度、参数扫描与求根 |
| `课程报告视频讲稿.md`、`课程报告视频讲稿-录屏版.md` | 普通讲解与录屏版讲稿 |
| `课程报告视频讲解脚本与讲稿.md` | 视频分镜、讲解脚本与录制指导 |
| `程序及数据文件/code/solver.py` | 网格、控制容积离散、线性求解、后处理和求根算法 |
| `程序及数据文件/code/exp1_verify.py` | 解析解验证、网格收敛性和求解器对比 |
| `程序及数据文件/code/exp2_design.py` | 基准工况分析、导热系数扫描和临界值求根 |
| `程序及数据文件/code/run_all.py` | 执行两项试验，生成数据和插图 |
| `程序及数据文件/code/check_results.py` | 用稀疏直接法独立复核存档数据 |
| `程序及数据文件/code/requirements.txt` | Python 依赖版本清单 |

`程序及数据文件/data/` 中保存报告使用的原始计算结果。

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 试验汇总及四级网格临界值 |
| `exp1_smooth_convergence.csv` | 光滑算例误差和收敛阶 |
| `exp1_grid_independence.csv` | 烟囱网格收敛性和热量平衡 |
| `exp1_solvers_N561.csv`、`exp1_solvers_N2121.csv` | 两种网格规模下的求解器性能 |
| `exp1_false_convergence.csv` | 不同迭代停止判据的比较 |
| `exp2_sweep_k1.csv` | 导热系数扫描结果 |
| `exp2_root_bisection.csv`、`exp2_root_secant.csv` | 两种求根方法的迭代记录 |

## Python 运行方法

使用 Python 3.10。在项目根目录下通过 PowerShell 运行。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r '.\程序及数据文件\code\requirements.txt'
.\.venv\Scripts\python.exe '.\程序及数据文件\code\run_all.py'
.\.venv\Scripts\python.exe '.\程序及数据文件\code\check_results.py'
```

主程序默认将复算数据和插图写入 `build/recheck/`，原始数据及报告插图仍保存在各自目录。复核脚本读取存档数据，检查四级网格结果及 15 个扫描点。单次求解计时可能随设备和系统负载变化。

## LaTeX 编译方法

在 Windows 下安装 TeX Live 或其他含 LuaLaTeX、CTeX 的发行版，并使用系统中文字体。在项目根目录下运行。

```powershell
Set-Location '报告Latex源代码'
lualatex -interaction=nonstopmode -halt-on-error report.tex
lualatex -interaction=nonstopmode -halt-on-error report.tex
```

源码引用 `figures/` 中已提供的插图，可直接编译。若采用复算结果更新报告，先核对数据与正文，再用 `build/recheck/report/figures/` 中相应的 PDF 插图替换报告插图。编译后可将 `report.pdf` 更新为根目录的提交版 PDF。
