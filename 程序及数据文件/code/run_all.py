"""run_all.py - 一键运行全部数值试验、导出数据表与生成插图。"""

import argparse
import json
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DEFAULT_OUTPUT_DIR = ROOT_DIR.parent / "build" / "recheck"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp1_verify import run_exp1
from exp2_design import run_exp2


def main(output_dir=DEFAULT_OUTPUT_DIR):
    """在独立目录下生成复算数据和插图。"""
    t0 = time.perf_counter()
    data_dir = output_dir / "data"
    fig_dir = output_dir / "report" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("[1/2] 运行试验一：几何与离散示意图、收敛阶验证、网格无关性与求解器对比 (图 1-4)...")
    res1 = run_exp1(data_dir, fig_dir)

    print("[2/2] 运行试验二：基准诊断、k1 扫描与临界值求根 (图 5-6)...")
    res2 = run_exp2(data_dir, fig_dir)

    elapsed = time.perf_counter() - t0
    summary = {"exp1": res1, "exp2": res2, "total_elapsed_sec": elapsed}
    with (data_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)

    m_base = res2["metrics_base"]
    crit = res2["critical_k1"]
    print(f"加密至 {crit['grids'][-1]['h']} m 时，临界导热系数为 {crit['grids'][-1]['k_crit']:.4f} W/(m*K)")
    print(f"完成！总耗时 {elapsed:.2f} s")
    print(f"基准内壁角点: {m_base['T_in_cor']:.2f} °C, 总散热量: {m_base['Q_in_trap']:.2f} W/m")
    print(f"工作网格临界导热系数 k1_max = {crit['secant_root']:.4f} W/(m*K) (割线法 {crit['secant_iters']} 步)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="输出根目录，默认为项目根目录下的 build/recheck")
    main(parser.parse_args().output_dir.resolve())
