"""问题一：传质系数 hm 与扩散前因子 D0 的单因素敏感性分析。

用法：
  python sensitivity_q1_hm_d0.py --project-root 路径/问题一完整成果

project-root 下应有 code/problem1.py、code/analytical.py、results/environment.json。
输出采用与敏感性情景相同的 N=400 网格作为基准，避免混用网格误差。
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


def to_json(value):
    """兼容 NumPy 标量和数组。"""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"无法序列化 {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True,
                        help="问题一项目根目录")
    parser.add_argument("--output", type=Path, default=Path("q1_hm_D0_sensitivity.json"))
    args = parser.parse_args()

    code_dir = (args.project_root / "code").resolve()
    if not (code_dir / "problem1.py").exists():
        raise FileNotFoundError(f"未找到 {code_dir / 'problem1.py'}")
    sys.path.insert(0, str(code_dir))
    q1 = importlib.import_module("problem1")

    # 每个情景均使用相同的有限体积网格与求解精度。
    settings = dict(n=400, step=2.0, rtol=1e-9)
    base = q1.run(**settings)
    c_base = float(base["mean"][-1, 1])
    results = []

    for parameter in ("hm", "D0"):
        for factor in (0.9, 1.1):
            p = q1.P.copy()
            p[parameter] *= factor
            sol = q1.run(**settings, p=p)
            mean_t = float(sol["mean"][-1, 0])
            mean_c = float(sol["mean"][-1, 1])
            results.append({
                "parameter": parameter,
                "factor": factor,
                "mean_temperature_C": mean_t,
                "mean_moisture_kgkg": mean_c,
                "relative_moisture_change_percent": 100 * (mean_c / c_base - 1),
                "mass_balance_residual_kgkg": float(sol["balance"]),
            })

    # 中心差分无量纲敏感性：正负情景均相对同网格基准计算。
    sensitivity = {}
    for parameter in ("hm", "D0"):
        low = next(x for x in results if x["parameter"] == parameter and x["factor"] == 0.9)
        high = next(x for x in results if x["parameter"] == parameter and x["factor"] == 1.1)
        sensitivity[parameter] = (
            (high["mean_moisture_kgkg"] - low["mean_moisture_kgkg"])
            / (0.2 * c_base)
        )

    report = {
        "model": "Q1: D(C)=D0*exp(-0.89/C)",
        "settings": settings,
        "baseline_mean_moisture_kgkg": c_base,
        "scenarios": results,
        "central_sensitivity": sensitivity,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=to_json), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=to_json))


if __name__ == "__main__":
    main()
