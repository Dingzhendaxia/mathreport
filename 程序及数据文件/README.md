# 方形工业烟囱二维稳态导热数值分析与防酸结露设计

本目录包含课程报告配套的全部 Python 计算程序、数值试验结果数据与报告插图。

## 目录结构

```text
程序及数据文件/
├── code/
│   ├── solver.py          # 核心离散、GEPP/Jacobi/GS/CG 求解器、后处理、外推与求根
│   ├── exp1_verify.py     # 试验一：图 1–2 示意图、收敛阶验证、网格收敛性、求解器对比与图 3–4
│   ├── exp2_design.py     # 试验二：一维对比、基准温度场诊断、k1 扫描与临界值求根及图 5–6
│   ├── run_all.py         # 主运行入口，复现两组试验数据与图 1–6
│   └── requirements.txt   # Python 第三方依赖版本清单
├── data/                  # run_all.py 输出的 9 个试验结果数据文件
└── report/
    └── figures/           # run_all.py 输出的正文插图 fig1–fig6（PDF/PNG）
```

## 运行环境与复现步骤

计算环境基于 **Python 3.10.6** 构建，依赖库版本见 `code/requirements.txt`（NumPy 1.26.4、SciPy 1.12.0、Matplotlib 3.10.9）。在 Windows 环境下于本目录执行：

```powershell
# 1. 创建虚拟环境并安装依赖
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt

# 2. 运行主入口脚本，在独立目录重算两组试验并生成图 1 至图 6
.\.venv\Scripts\python.exe code\run_all.py --output-dir recheck

# 3. 用稀疏直接法复核存档数据
.\.venv\Scripts\python.exe ..\check_results.py
```

## 数据文件清单（`data/`）

| 文件名 | 内容说明 |
| :--- | :--- |
| `summary.json` | 全部数值试验核心指标，含 exp2.critical_k1.grids 中的临界值与工作网格取值复核 |
| `exp1_smooth_convergence.csv` | 光滑解析解基准四级网格误差与收敛阶 |
| `exp1_grid_independence.csv` | 烟囱四级网格条件数、特征温度与能量守恒 |
| `exp1_solvers_N561.csv` / `exp1_solvers_N2121.csv` | 561 节点比较四种自编方法与 SciPy，2121 节点比较 GEPP、CG 和 SciPy |
| `exp1_false_convergence.csv` | Jacobi 相邻迭代差/残差判据与 CG 容差对比（$N=561$） |
| `exp2_sweep_k1.csv` | 单层耐火砖导热系数 $k_1$ 敏感性扫描 |
| `exp2_root_bisection.csv` / `exp2_root_secant.csv` | 二分法与割线法求取临界 $k_{1,\max}$ 迭代历程 |

## 结果与报告的对应关系

上面的命令将新结果写入 `recheck/data/` 和 `recheck/report/figures/`。省略输出目录会覆盖存档数据和插图。若使用项目根目录已有的虚拟环境，参见[根目录说明](../README.md)。

[独立复核脚本](../check_results.py) 读取本目录的 `data/summary.json`，用稀疏直接法检查四套网格的存档根，并复核 15 个扫描点。基准风险占比由 10 mm 网格的 5.62% 变为 1.25 mm 网格的 5.58%。表 7 末列固定导热系数为 0.9092 W/(m·K)，与基准工况的 1.40 W/(m·K) 分开计算。

表 4 的耗时取自存档 CSV，重复运行会有变化。表 5 的误差以稀疏直接解为参照。割线法记录的前两行是初值，后四行是更新。图 6(b) 第 0 步对应第二个初值。

试验一先用解析解验证离散精度，再检查烟囱网格和求解器。561 节点比较全部方法，2121 节点比较 GEPP、CG 和 SciPy 稀疏直接法。试验二用 2121 节点计算基准温度场，扫描导热系数并求临界值，再将步长逐次减半至 1.25 mm 复核临界值。图 1–4 和图 5–6 分别在两个试验脚本的 draw_fig 函数中绘制。
