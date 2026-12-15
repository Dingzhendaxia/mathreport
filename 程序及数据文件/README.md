# 方形工业烟囱二维稳态导热与防酸露点设计的数值求解与分析

《数值分析》课程项目代码、可复现实验数据与 LaTeX 课程报告归档工程。
按本文档说明**独立配置环境、复现实验数据与图表、修改代码并重新编译 PDF**。

---

## 一、快速查看成果

- **完整课程报告（已编译定稿）**：[`report/report.pdf`](report/report.pdf)
- **数值实验原始结果（CSV / JSON）**：[`data/`](data/)
- **报告插图（PDF 矢量图 + PNG 位图）**：[`report/figures/`](report/figures/)

---

## 二、项目文件架构（Tree）

```text
数值分析/
├── README.md                                  # 项目说明、环境配置、运行复现与 LaTeX 编译指南
├── .gitignore                                 # Git 忽略规则（排除缓存、虚拟环境与编译中间产物）
├── code/                                      # Python 数值求解与实验脚本
│   ├── requirements.txt                       # Python 第三方依赖清单 (numpy, scipy, matplotlib)
│   ├── solver.py                              # 烟囱几何网格剖分、有限体积矩阵组装、4 种求解器与后处理
│   ├── exp1_verify.py                         # 试验一：解析解二阶收敛阶验证、网格无关性、求解器对比与假收敛
│   ├── exp2_design.py                         # 试验二：一维对比、基准工况诊断、k1 扫描与求根、双层保温改造
│   ├── exp3_validation.py                     # 试验三：一维解析基准验证（对流边界/双层界面）与参数敏感性分析
│   └── run_all.py                             # 一键运行全部试验（试验一～三），导出数据与 fig3–fig7
├── data/                                      # 实验输出数据（共 13 个文件：11 个 CSV + 2 个 JSON）
│   ├── summary.json                           # 试验一、二汇总指标与总耗时
│   ├── exp1_smooth_convergence.csv            # 单位方板光滑解析解收敛阶数据
│   ├── exp1_grid_independence.csv             # 烟囱四级网格无关性与能量守恒验证
│   ├── exp1_solvers_N561.csv                  # N=561 网格下各求解器迭代步数、残差与耗时
│   ├── exp1_solvers_N2121.csv                 # N=2121 网格下各求解器迭代步数、残差与耗时
│   ├── exp1_false_convergence.csv             # Jacobi 步差判据 vs 相对残差判据假收敛对比
│   ├── exp2_sweep_k1.csv                      # 导热系数 k1 参数扫描数据
│   ├── exp2_root_bisection.csv                # 二分法求解临界 k1_max 迭代过程
│   ├── exp2_root_secant.csv                   # 割线法求解临界 k1_max 迭代过程
│   ├── exp2_insulation.csv                    # 双层复合外保温厚度优化仿真数据
│   ├── exp3_slab_validation.csv               # 试验三：大宽厚比烟囱与一维解析解逐点误差对比
│   ├── exp3_sensitivity.csv                   # 试验三：对流换热系数与环境温度等参数敏感性分析
│   └── exp3_summary.json                      # 试验三汇总指标
└── report/                                    # LaTeX 课程报告源码、插图与成品 PDF
    ├── report.tex                             # 课程报告 LaTeX 源码（XeLaTeX 编译）
    ├── report.pdf                             # 编译成品 PDF 报告
    └── figures/                               # 报告插图（fig1–fig2 为示意图，fig3–fig7 由代码自动生成）
        ├── fig1_geometry_domain.{pdf,png}     # 烟囱几何区域与 1/8 对称简化示意图
        ├── fig2_control_volumes.{pdf,png}     # 有限体积控制体与边界/角点离散示意图
        ├── fig3_convergence_and_sparsity.{pdf,png}
        ├── fig4_solvers_comparison.{pdf,png}
        ├── fig5_baseline_field.{pdf,png}
        ├── fig6_param_sweep_and_root_layout.{pdf,png}
        └── fig7_insulation_comparison.{pdf,png}
```

---

## 三、Python 环境配置

- **Python 版本**：**Python 3.10**（本工程已在 **3.10.6** 上完整验证，`run_all.py` 全流程跑通，报告数值可复现）。任务书允许 3.10–3.12，但本工程锁定 3.10 以保证与依赖版本匹配；**不建议用 3.13 及以上**，否则需改用 NumPy 2.x，可能与本文结果不一致。
- **核心依赖**（见 `code/requirements.txt`，已精确锁定版本）：
  - `numpy==1.26.4`
  - `scipy==1.12.0`
  - `matplotlib==3.10.9`
  - 其余间接依赖（contourpy、pillow、fonttools 等）由 pip 自动解析安装，无需手动指定。

在项目根目录下任选以下一种方式创建虚拟环境并安装依赖：

### 方式 A：使用标准库 `venv` + `pip`（通用推荐）

**Windows (PowerShell)：**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r code\requirements.txt
```

> 若 `py -3.10` 提示找不到版本，先运行 `py -0p` 查看系统已安装的 Python 版本，再用对应版本创建；若激活脚本被安全策略拦截，先执行
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

**Linux / macOS (Bash/Zsh)：**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r code/requirements.txt
```

### 方式 B：使用 `uv`（快速安装）

```powershell
uv venv .venv --python 3.10
uv pip install -r code/requirements.txt
```

### 方式 C：使用 `conda`

```bash
conda create -n num_analysis python=3.10 -y
conda activate num_analysis
pip install -r code/requirements.txt
```

> **绘图字体说明**：`code/exp1_verify.py` 中 `setup_plot()` 优先使用 `STSong`（华文宋体）渲染中文图表标签，并回退到 `Times New Roman`、`DejaVu Serif`。若在 Linux 或未安装华文字体的环境中运行时出现中文方块（缺字警告），可将 `code/exp1_verify.py` 第 20 行的 `"font.serif"` 列表替换为本机已安装的中文字体（如 `"SimHei"`、`"Microsoft YaHei"` 或 `"Noto Serif CJK SC"`）。

> **已知注意事项（等高线标注）**：`code/exp2_design.py` 中图 7 的 `clabel` 要求其 `levels` 与上方 `contour` 的 `levels` **完全一致**（均为 `[30, 60, 90, 120, 145]`）。若只标注其中一部分层级，在含 NaN 的空腔温度场上会触发 `IndexError: list index out of range`。源码已按一致层级修正，请勿改回不一致写法。

---

## 四、代码运行与实验复现

激活 Python 环境后，在**项目根目录**下执行：

### 1. 一键运行全部试验（推荐）

```powershell
python code/run_all.py
```

运行后将依次执行：

1. **试验一（`exp1_verify.py`）**：单位方板解析解二阶收敛验证、四级网格无关性与能量守恒校核、4 种求解器（GEPP、Jacobi、Gauss-Seidel、稀疏 CG）性能对比与假收敛验证，更新 `data/exp1_*.csv` 与 `report/figures/fig3_*`、`fig4_*`。
2. **试验二（`exp2_design.py`）**：一维/二维温差诊断、基准温度场绘制、导热系数 $k_1$ 扫描与二分法/割线法求根、双层外保温改造仿真，更新 `data/exp2_*.csv` 与 `report/figures/fig5_*`、`fig6_*`、`fig7_*`。
3. **试验三（`exp3_validation.py`）**：一维平壁解析基准逐点校核（含对流边界与双层界面）及关键热工参数敏感性分析，更新 `data/exp3_*.csv` 与 `data/exp3_summary.json`。
4. 导出总汇总文件 `data/summary.json`（全流程总耗时约 15–25 秒，视 CPU 性能而定）。

### 2. 单独运行或二次修改

- **单独运行试验三**：
  ```powershell
  python code/exp3_validation.py
  ```
- **参数修改与二次开发**：
  - 几何尺寸、物性参数、边界对流条件、求解器实现与后处理函数均封装在 `code/solver.py` 中。
  - 若需调整设计工况（如酸露点阈值、保温层厚度范围或导热系数扫描区间），可直接修改 `code/exp2_design.py` 后重新运行 `python code/run_all.py`。

---

## 五、LaTeX 环境与编译说明

### 1. 环境与宏包要求

- **TeX 发行版**：TeX Live 2022 及以上，或 MiKTeX（建议完整安装或开启自动下载缺失宏包）。
- **编译引擎**：必须使用 **XeLaTeX**（`xelatex`），不可使用 `pdflatex`。
- **主要依赖宏包**：`ctexart`、`geometry`、`amsmath`、`amssymb`、`booktabs`、`graphicx`、`array`、`tabularx`、`caption`、`enumitem`、`hyperref`。

### 2. 中文字体说明（重要）

`report/report.tex` 第 3 行使用了 `fontset=none`，并在第 9–30 行显式指定了华文字体族（`STSong`、`STXihei`、`STFangsong`、`STKaiti`）。

- 若你的系统已安装上述华文字体（macOS 自带，Windows 安装 Office/WPS 或华文字库后通常具备），可直接编译。
- 若编译时提示找不到 `STSong` 等字体（常见于纯净 Windows 或 Linux 环境），请做如下二选一修改：
  1. **Windows 通用方案**：将 `report/report.tex` 第 3 行的 `fontset=none` 改为 `fontset=windows`，并注释掉第 9–30 行的 `\setCJK...` 与 `\ProvideDocumentCommand` 字体配置；
  2. **Linux / 跨平台开源字体方案**：改为 `fontset=fandol`（或 `fontset=ubuntu`），同样注释第 9–30 行自定义字体配置。

### 3. 编译命令

在 `report/` 目录下连续执行两次 `xelatex`（第二次用于更新图表、表格与公式的交叉引用）：

```powershell
cd report
xelatex -interaction=nonstopmode -file-line-error report.tex
xelatex -interaction=nonstopmode -file-line-error report.tex
```

编译成功后将生成 `report/report.pdf`。若使用 VS Code + **LaTeX Workshop** 插件，可在插件配置中将默认配方设为 `xelatex -> xelatex`。

---

## 六、核心计算结果速览

1. **一维误判与二维角点冷点诊断（$h=0.01\;\mathrm{m},\, N=2121$）**
   - 一维平壁手算内壁温 $150.70\,^\circ\mathrm{C}$，单位高度散热量 $2812.33\;\mathrm{W/m}$。
   - 二维控制体求解：内壁直边中点 $150.35\,^\circ\mathrm{C}$，但**内凹角点降至 $124.75\,^\circ\mathrm{C}$**（低于酸露点 $135\,^\circ\mathrm{C}$ 达 $10.25\,^\circ\mathrm{C}$），内壁 $5.62\%$ 周长落入结露风险区，总散热量 $3196.18\;\mathrm{W/m}$（较一维估算高 $13.65\%$）。
2. **格式验证与 4 种手写求解器对比**
   - 单位方板光滑解析解达到二阶收敛（$p_\infty = 1.999,\, p_{L_2} = 2.018$）；烟囱四级网格复化梯形能量守恒偏差维持在 $10^{-15}\sim 10^{-13}$ 量级。
   - **稀疏共轭梯度法（CG）**在 $N=2121$ 网格上仅需 $181$ 步（耗时约 $4\;\mathrm{ms}$，较手写 GEPP 提速两千余倍）；容差对比验证了 Jacobi 步差判据约 $91$ 倍的假收敛误差放大效应。
3. **防酸露点选材与外保温改造**
   - **单层换砖临界导热系数**：割线法经 $4$ 步收敛至 $|g|=5.06\times 10^{-10}\,^\circ\mathrm{C}$，求得 $k_{1,\max} = 0.9092\;\mathrm{W/(m\cdot K)}$。
   - **双层复合外保温改造**：外敷 **$\delta_2 = 40\;\mathrm{mm}$** 轻质保温层（$k_2 = 0.25\;\mathrm{W/(m\cdot K)}$），可将最冷角点升至 **$142.69\,^\circ\mathrm{C}$**（安全裕度 $+7.69\,^\circ\mathrm{C}$），总散热量降至 $2010.61\;\mathrm{W/m}$（节能率 $37.09\%$）。
