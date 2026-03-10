# -*- coding: utf-8 -*-
"""
Parametric custom functions + intersections (tangency-aware)
-----------------------------------------------------------
以「一個 function template + 多組參數」產生多條 f(x)，偵測交點（含切觸）、繪圖與輸出 CSV。

基本用法：
python cross.py
python cross.py --template function.txt --params params_u.csv \
        --xmin 0.35 --xmax 3.3 --num 295001 \
        --csv functions_and_crosses.csv --png functions_plot.png \
        --intersections intersections.csv \
        --monotonicity-report monotonicity_report.csv \
        --check-monotonic \
        --tol 1e-10 --atol-factor 1e-9 --dedup-eps 1e-8 --max-iter 80

輸入檔：
1) function.txt
   - 只需一行表達式（忽略空行與 # 註解），用到 x 與你的參數名；支援 ^ 轉 **。
   - 僅支援白名單數學函式與常數，不支援任意 np.* 存取。
   - 例： a*x**2 + b*x + c
2) params.csv
   - 第一欄 name（每條曲線名稱，必須非空且唯一），其餘欄為樣板用到的參數（皆需數值）。
   - 例：
       name,a,b,c
       f1,-2.5,4,1
       f2,0,0,2.6

輸出：
- functions_and_crosses.csv：網格上的所有函數值 + 交點插列（cross_pairs 標示 "fA=fB"）
- functions_plot.png：所有曲線 + 交點標示與標注
- intersections.csv（若指定 --intersections）：僅交點清單（func1, func2, x, y）
- monotonicity_report.csv（若指定 --monotonicity-report）：每條曲線的單調性摘要

選項說明（重點）：
- --tol：根搜尋二分法的函數值容忍；--max-iter：最大迭代
- --atol-factor：切觸/近零判定的自動縮放絕對容忍（依曲線量級自動縮放）
- --dedup-eps：同一對函數交點去重的相對閾值（對 x 座標）
- --[no-]check-monotonic：開關單調性檢查、報表輸出與圖上標示
- 常數模板（例如 c）會自動 broadcast 成整條水平線
"""
import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------
# 白名單數學環境（限制 eval 名稱）
# ----------------------------
ALLOWED_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "where": np.where,
    "heaviside": np.heaviside,
    "sign": np.sign,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "pi": np.pi,
    "e": np.e,
    "ln": np.log,
}
ALLOWED_ENV = {"__builtins__": {}}
ALLOWED_ENV.update(ALLOWED_FUNCS)


# ----------------------------
# I/O：讀 template 與 params
# ----------------------------
def read_template_expr(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Template file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            return s.replace("^", "**")
    raise ValueError("Template file has no expression line (non-empty, non-comment).")


def read_params_csv(path: str) -> List[Tuple[str, Dict[str, float]]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Params CSV not found: {path}")
    df = pd.read_csv(path)
    if "name" not in df.columns:
        raise ValueError("Params CSV must have a 'name' column.")
    param_cols = [c for c in df.columns if c != "name"]
    if not param_cols:
        raise ValueError("Params CSV must provide at least one parameter column besides 'name'.")

    normalized_names = df["name"].map(lambda v: "" if pd.isna(v) else str(v).strip())
    empty_rows = [str(i + 2) for i, name in enumerate(normalized_names) if not name]
    if empty_rows:
        raise ValueError(f"Params CSV has empty 'name' value(s) at row(s): {', '.join(empty_rows)}")

    duplicate_names = sorted(normalized_names[normalized_names.duplicated(keep=False)].unique().tolist())
    if duplicate_names:
        raise ValueError(f"Params CSV has duplicate function name(s): {', '.join(duplicate_names)}")

    df = df.copy()
    df["name"] = normalized_names

    funs: List[Tuple[str, Dict[str, float]]] = []
    for _, row in df.iterrows():
        name = str(row["name"])
        params: Dict[str, float] = {}
        for p in param_cols:
            try:
                params[p] = float(row[p])
            except Exception as exc:
                raise ValueError(f"Invalid value for parameter '{p}' in row '{name}': {row[p]}") from exc
        funs.append((name, params))
    return funs


def compile_template_expr(expression: str, param_names: List[str]):
    try:
        compiled = compile(expression, "<template>", "eval")
    except SyntaxError as exc:
        raise ValueError(f"Template expression has invalid syntax: {exc.msg}") from exc

    allowed_names = set(ALLOWED_FUNCS.keys()) | {"x"} | set(param_names)
    unknown_names = sorted(set(compiled.co_names) - allowed_names)
    if unknown_names:
        raise ValueError(
            "Template expression uses unsupported identifier(s): "
            f"{', '.join(unknown_names)}. "
            "Only x, params.csv columns, and the whitelisted math names are allowed."
        )
    return compiled


# ----------------------------
# 產生 φ(x, **params) 可向量化呼叫
# ----------------------------
def make_phi(compiled_expression):
    def phi(x, **kwargs):
        x_array = np.asarray(x, dtype=float)
        local_env = {"x": x_array}
        for k, v in kwargs.items():
            local_env[k] = float(v)

        result = eval(compiled_expression, ALLOWED_ENV, local_env)
        result_array = np.asarray(result, dtype=float)

        if result_array.shape == x_array.shape:
            return result_array
        if result_array.shape == ():
            return np.full(x_array.shape, float(result_array), dtype=float)
        try:
            return np.broadcast_to(result_array, x_array.shape).astype(float, copy=False)
        except ValueError as exc:
            raise RuntimeError(
                f"Template evaluation returned shape {result_array.shape}, expected {x_array.shape}"
            ) from exc

    return phi


# ----------------------------
# 數值輔助
# ----------------------------
def bisection_root(g, a, b, max_iter=80, tol=1e-10):
    fa = g(a)
    fb = g(b)
    if not (np.isfinite(fa) and np.isfinite(fb)):
        return None
    if abs(fa) < tol:
        return a
    if abs(fb) < tol:
        return b
    if fa * fb > 0:
        return None
    left, right = a, b
    fleft = fa
    for _ in range(max_iter):
        mid = 0.5 * (left + right)
        fmid = g(mid)
        if not np.isfinite(fmid):
            return None
        if abs(fmid) < tol or (right - left) < tol * (1 + abs(mid)):
            return mid
        if fleft * fmid <= 0:
            right = mid
        else:
            left, fleft = mid, fmid
    return 0.5 * (left + right)


def pair_abs_tol(y1: np.ndarray, y2: np.ndarray, atol_factor: float) -> float:
    finite_y1 = y1[np.isfinite(y1)]
    finite_y2 = y2[np.isfinite(y2)]
    if finite_y1.size or finite_y2.size:
        finite_all = np.concatenate([finite_y1, finite_y2])
        scale = float(np.max(np.abs(finite_all)))
    else:
        scale = 1.0
    return atol_factor * max(scale, 1.0)


def classify_step_sign(value: float, tol: float) -> int:
    if value > tol:
        return 1
    if value < -tol:
        return -1
    return 0


def monotonic_kind_to_zh(kind: str) -> str:
    labels = {
        "nondecreasing": "整段單調遞增",
        "nonincreasing": "整段單調遞減",
        "constant": "整段近似常數",
        "non_monotonic": "非單調",
        "discontinuous_non_monotonic": "有斷點，視為非單調",
        "insufficient_finite_points": "有效點不足，無法判定",
    }
    return labels.get(kind, kind)


def build_monotonic_summary_zh(row: Dict[str, object]) -> str:
    y_min = row["y_min"]
    y_max = row["y_max"]
    value_range = f"{y_min:.12g} ~ {y_max:.12g}" if np.isfinite(y_min) and np.isfinite(y_max) else "無有效值域"

    if row["monotonic_kind"] == "discontinuous_non_monotonic":
        return (
            f"{row['monotonic_label_zh']}；共有 {row['finite_points']} 個有效點、"
            f"{row['nonfinite_points']} 個非有限點，值域 {value_range}。"
        )
    if row["monotonic_kind"] == "insufficient_finite_points":
        return f"{row['monotonic_label_zh']}；只有 {row['finite_points']} 個有效點。"
    if row["monotonic_kind"] == "constant":
        return f"{row['monotonic_label_zh']}；共有 {row['finite_points']} 個有效點，值域 {value_range}。"
    if row["monotonic_kind"] == "nondecreasing":
        return f"{row['monotonic_label_zh']}；共有 {row['finite_points']} 個有效點，值域 {value_range}。"
    if row["monotonic_kind"] == "nonincreasing":
        return f"{row['monotonic_label_zh']}；共有 {row['finite_points']} 個有效點，值域 {value_range}。"
    return (
        f"{row['monotonic_label_zh']}；共有 {row['finite_points']} 個有效點，"
        f"明顯上升 {row['positive_steps']} 步、明顯下降 {row['negative_steps']} 步，值域 {value_range}。"
    )


def build_monotonic_summary_en(row: Dict[str, object]) -> str:
    y_min = row["y_min"]
    y_max = row["y_max"]
    value_range = f"{y_min:.12g} ~ {y_max:.12g}" if np.isfinite(y_min) and np.isfinite(y_max) else "no finite range"

    if row["monotonic_kind"] == "discontinuous_non_monotonic":
        return (
            f"Discontinuous and treated as non-monotonic; "
            f"finite_points={row['finite_points']}, nonfinite_points={row['nonfinite_points']}, "
            f"range={value_range}."
        )
    if row["monotonic_kind"] == "insufficient_finite_points":
        return f"Insufficient finite points; finite_points={row['finite_points']}."
    if row["monotonic_kind"] == "constant":
        return f"Approximately constant; finite_points={row['finite_points']}, range={value_range}."
    if row["monotonic_kind"] == "nondecreasing":
        return f"Nondecreasing; finite_points={row['finite_points']}, range={value_range}."
    if row["monotonic_kind"] == "nonincreasing":
        return f"Nonincreasing; finite_points={row['finite_points']}, range={value_range}."
    return (
        f"Non-monotonic; finite_points={row['finite_points']}, "
        f"positive_steps={row['positive_steps']}, negative_steps={row['negative_steps']}, "
        f"range={value_range}."
    )


def detect_non_monotonic_plot_segments(
    x_grid: np.ndarray,
    y: np.ndarray,
    row: Dict[str, object],
) -> List[Tuple[int, int]]:
    if row["monotonic_kind"] != "non_monotonic":
        return []

    y = np.asarray(y, dtype=float)
    pair_finite = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    dy = np.diff(y)
    atol = float(row["atol_used"])
    step_signs = np.zeros(len(dy), dtype=int)
    step_signs[pair_finite & (dy > atol)] = 1
    step_signs[pair_finite & (dy < -atol)] = -1

    pos_steps = int(row["positive_steps"])
    neg_steps = int(row["negative_steps"])
    if pos_steps == 0 or neg_steps == 0:
        return []
    if pos_steps == neg_steps:
        marked = step_signs != 0
    elif pos_steps > neg_steps:
        marked = step_signs < 0
    else:
        marked = step_signs > 0

    intervals: List[Tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(marked):
        if flag and start is None:
            start = idx
        elif (not flag) and start is not None:
            intervals.append((start, idx + 1))
            start = None
    if start is not None:
        intervals.append((start, len(marked) + 1))
    return intervals


def analyze_monotonicity(
    x_grid: np.ndarray,
    values: Dict[str, np.ndarray],
    atol_factor: float = 1e-9,
):
    reports = []
    for name in sorted(values.keys()):
        y = np.asarray(values[name], dtype=float)
        finite_mask = np.isfinite(x_grid) & np.isfinite(y)
        finite_points = int(np.count_nonzero(finite_mask))
        nonfinite_points = int(len(y) - finite_points)
        finite_segments = 0
        diffs = []
        start = None

        for idx, ok in enumerate(finite_mask):
            if ok and start is None:
                start = idx
            elif (not ok) and start is not None:
                segment_len = idx - start
                if segment_len >= 1:
                    finite_segments += 1
                if segment_len >= 2:
                    diffs.append(np.diff(y[start:idx]))
                start = None
        if start is not None:
            segment_len = len(y) - start
            if segment_len >= 1:
                finite_segments += 1
            if segment_len >= 2:
                diffs.append(np.diff(y[start:]))

        finite_y = y[finite_mask]
        scale = float(np.max(np.abs(finite_y))) if finite_y.size else 1.0
        scale = max(scale, 1.0)
        atol = atol_factor * scale
        dy = np.concatenate(diffs) if diffs else np.array([], dtype=float)
        has_discontinuity = bool(nonfinite_points > 0 or finite_segments != 1)

        nondecreasing = bool(dy.size) and bool(np.all(dy >= -atol))
        nonincreasing = bool(dy.size) and bool(np.all(dy <= atol))

        if has_discontinuity:
            monotonic_kind = "discontinuous_non_monotonic"
            is_monotonic = False
        elif finite_points < 2 or dy.size == 0:
            monotonic_kind = "insufficient_finite_points"
            is_monotonic = False
        elif nondecreasing and nonincreasing:
            monotonic_kind = "constant"
            is_monotonic = True
        elif nondecreasing:
            monotonic_kind = "nondecreasing"
            is_monotonic = True
        elif nonincreasing:
            monotonic_kind = "nonincreasing"
            is_monotonic = True
        else:
            monotonic_kind = "non_monotonic"
            is_monotonic = False

        if dy.size:
            min_step = float(np.min(dy))
            max_step = float(np.max(dy))
            positive_steps = int(np.count_nonzero(dy > atol))
            negative_steps = int(np.count_nonzero(dy < -atol))
        else:
            min_step = np.nan
            max_step = np.nan
            positive_steps = 0
            negative_steps = 0

        reports.append(
            {
                "name": name,
                "monotonic_kind": monotonic_kind,
                "monotonic_label_zh": monotonic_kind_to_zh(monotonic_kind),
                "is_monotonic": bool(is_monotonic),
                "has_discontinuity": bool(has_discontinuity),
                "finite_points": finite_points,
                "nonfinite_points": nonfinite_points,
                "finite_segments": finite_segments,
                "y_min": float(np.min(finite_y)) if finite_y.size else np.nan,
                "y_max": float(np.max(finite_y)) if finite_y.size else np.nan,
                "min_step": min_step,
                "max_step": max_step,
                "positive_steps": positive_steps,
                "negative_steps": negative_steps,
                "atol_used": float(atol),
            }
        )
        reports[-1]["summary_zh"] = build_monotonic_summary_zh(reports[-1])
        reports[-1]["summary_en"] = build_monotonic_summary_en(reports[-1])
    return reports


# ----------------------------
# 主邏輯：掃描、切觸感知、交點去重
# ----------------------------
def find_intersections_template(
    compiled_expression,
    param_funcs: List[Tuple[str, Dict[str, float]]],
    x_min: float,
    x_max: float,
    num: int = 1201,
    tol: float = 1e-10,
    max_iter: int = 80,
    atol_factor: float = 1e-9,
    dedup_eps: float = 1e-8,
):
    phi = make_phi(compiled_expression)
    x_grid = np.linspace(x_min, x_max, num=num, dtype=float)

    values: Dict[str, np.ndarray] = {}
    for name, params in param_funcs:
        y = np.asarray(phi(x_grid, **params), dtype=float)
        if y.shape != x_grid.shape:
            raise RuntimeError(f"{name}(x) did not return shape {x_grid.shape}")
        values[name] = y

    df = pd.DataFrame({"x": x_grid})
    for name in sorted(values.keys()):
        df[name] = values[name]
    df["cross_pairs"] = ""

    intersections: List[Tuple[str, str, float, float]] = []
    names = sorted(values.keys())
    pmap = {name: params for name, params in param_funcs}

    def pair_diff_value(n1: str, n2: str, xx: float) -> float:
        xx_array = np.array([xx], dtype=float)
        return float(phi(xx_array, **pmap[n1])[0] - phi(xx_array, **pmap[n2])[0])

    def is_duplicate_pair(n1: str, n2: str, xr: float) -> bool:
        return any(
            {n1, n2} == {p1, p2}
            and abs(xr - x0) <= dedup_eps * max(1.0, abs(xr), abs(x0))
            for (p1, p2, x0, _) in intersections
        )

    def record_intersection(n1: str, n2: str, xr: float, ystar: float = None) -> bool:
        nonlocal df
        if not np.isfinite(xr):
            return False
        if is_duplicate_pair(n1, n2, xr):
            return False

        if ystar is None:
            ystar = float(phi(np.array([xr], dtype=float), **pmap[n1])[0])
        if not np.isfinite(ystar):
            return False

        intersections.append((n1, n2, xr, ystar))
        tag = f"{n1}={n2}"
        idx = int(np.argmin(np.abs(x_grid - xr)))
        df.at[idx, "cross_pairs"] = df.at[idx, "cross_pairs"] + (";" if df.at[idx, "cross_pairs"] else "") + tag

        new_row = {col: np.nan for col in df.columns}
        new_row["x"] = xr
        new_row[n1] = ystar
        new_row[n2] = ystar
        new_row["cross_pairs"] = tag
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        return True

    for i_name, n1 in enumerate(names):
        for n2 in names[i_name + 1 :]:
            y1 = values[n1]
            y2 = values[n2]
            diff = y1 - y2
            finite = np.isfinite(diff)
            atol = pair_abs_tol(y1, y2, atol_factor)
            slope_tol = max(atol, np.finfo(float).eps)

            for k in range(len(x_grid) - 1):
                if not (finite[k] and finite[k + 1]):
                    continue
                a, b = x_grid[k], x_grid[k + 1]
                da, db = diff[k], diff[k + 1]
                bracket = (abs(da) <= atol) or (abs(db) <= atol) or (da * db < 0.0)
                if not bracket:
                    continue

                root = bisection_root(
                    lambda xx, left=n1, right=n2: pair_diff_value(left, right, xx),
                    a,
                    b,
                    max_iter=max_iter,
                    tol=tol,
                )
                if root is None:
                    continue
                ystar = float(phi(np.array([root], dtype=float), **pmap[n1])[0])
                record_intersection(n1, n2, float(root), ystar)

            near_idx = np.where(finite & (np.abs(diff) <= atol))[0]
            for k in near_idx:
                xr = float(x_grid[k])
                yr = float(y1[k])
                record_intersection(n1, n2, xr, yr)

            for k in range(1, len(x_grid) - 1):
                if not (finite[k - 1] and finite[k] and finite[k + 1]):
                    continue

                left_step = diff[k] - diff[k - 1]
                right_step = diff[k + 1] - diff[k]
                left_sign = classify_step_sign(float(left_step), slope_tol)
                right_sign = classify_step_sign(float(right_step), slope_tol)
                has_turn = (
                    (left_sign <= 0 <= right_sign) or (left_sign >= 0 >= right_sign)
                ) and not (left_sign == 0 and right_sign == 0)
                if not has_turn:
                    continue

                xs = x_grid[k - 1 : k + 2]
                ds = diff[k - 1 : k + 2]
                try:
                    qa, qb, _ = np.polyfit(xs, ds, 2)
                except np.linalg.LinAlgError:
                    continue
                if abs(qa) <= np.finfo(float).eps:
                    continue

                vertex = float(-qb / (2.0 * qa))
                x_tol = tol * max(1.0, abs(vertex))
                if vertex < xs[0] - x_tol or vertex > xs[-1] + x_tol:
                    continue

                g_vertex = pair_diff_value(n1, n2, vertex)
                if not np.isfinite(g_vertex) or abs(g_vertex) > atol:
                    continue

                ystar = float(phi(np.array([vertex], dtype=float), **pmap[n1])[0])
                record_intersection(n1, n2, vertex, ystar)

    df = df.sort_values("x", kind="mergesort").reset_index(drop=True)
    return df, intersections, x_grid, values


def main():
    ap = argparse.ArgumentParser(description="Parametric f(x) intersections (template + params, tangency-aware).")
    ap.add_argument(
        "--template",
        type=str,
        default="function.txt",
        help="Path to template expression file (whitelisted math names only; no np.*).",
    )
    ap.add_argument(
        "--params",
        type=str,
        default="params_u.csv",
        help="Path to CSV with unique non-empty name and parameter columns.",
    )
    ap.add_argument("--xmin", type=float, default=0.35)
    ap.add_argument("--xmax", type=float, default=3.3)
    ap.add_argument("--num", type=int, default=295001, help="Number of grid points (>=3).")
    ap.add_argument("--csv", type=str, default="functions_and_crosses.csv", help="Output CSV path (wide table).")
    ap.add_argument("--png", type=str, default="functions_plot.png", help="Output plot path (PNG).")
    ap.add_argument("--intersections", type=str, default=None, help="Optional path to save intersections.csv")
    ap.add_argument("--tol", type=float, default=1e-10, help="Function tolerance for bisection root finder.")
    ap.add_argument("--max-iter", type=int, default=100, help="Max iterations for bisection root finder.")
    ap.add_argument(
        "--atol-factor",
        type=float,
        default=1e-9,
        help="Near-zero absolute tolerance factor (scaled by curve magnitude).",
    )
    ap.add_argument(
        "--dedup-eps",
        type=float,
        default=1e-8,
        help="Relative epsilon for de-duplicating intersections of the same pair.",
    )
    ap.add_argument(
        "--check-monotonic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable monotonicity checks, plot highlighting, and monotonicity report output.",
    )
    ap.add_argument(
        "--monotonic-atol-factor",
        type=float,
        default=1e-9,
        help="Absolute tolerance factor for monotonicity checks on continuous curves.",
    )
    ap.add_argument(
        "--monotonicity-report",
        type=str,
        default=None,
        help="Optional path to save per-function monotonicity summary CSV (includes discontinuity flag).",
    )
    args = ap.parse_args()

    expr = read_template_expr(args.template)
    param_funcs = read_params_csv(args.params)
    param_cols = [c for c in pd.read_csv(args.params, nrows=0).columns if c != "name"]
    compiled_expr = compile_template_expr(expr, param_cols)

    if args.xmin >= args.xmax:
        raise ValueError("xmin must be < xmax")
    if args.num < 3:
        raise ValueError("num must be >= 3")

    df, inters, x_grid, values = find_intersections_template(
        compiled_expr,
        param_funcs,
        args.xmin,
        args.xmax,
        args.num,
        tol=args.tol,
        max_iter=args.max_iter,
        atol_factor=args.atol_factor,
        dedup_eps=args.dedup_eps,
    )
    monotonicity = []
    if args.check_monotonic:
        monotonicity = analyze_monotonicity(
            x_grid,
            values,
            atol_factor=args.monotonic_atol_factor,
        )

    df.to_csv(args.csv, index=False, float_format="%.12g")
    print(f"[info] CSV saved to: {os.path.abspath(args.csv)}")

    fig, ax = plt.subplots(figsize=(8, 5))
    monotonicity_by_name = {row["name"]: row for row in monotonicity}
    highlight_label_added = False
    for name, _ in sorted(param_funcs, key=lambda t: t[0]):
        ax.plot(df["x"], df[name], label=name)
        if args.check_monotonic and name in monotonicity_by_name:
            highlight_ranges = detect_non_monotonic_plot_segments(
                x_grid,
                values[name],
                monotonicity_by_name[name],
            )
            for start, end in highlight_ranges:
                ax.plot(
                    x_grid[start:end],
                    values[name][start:end],
                    color="crimson",
                    linewidth=3.0,
                    alpha=0.9,
                    solid_capstyle="round",
                    label="non-monotonic segment" if not highlight_label_added else None,
                )
                highlight_label_added = True
    if inters:
        xs = [r[2] for r in inters]
        ys = [r[3] for r in inters]
        ax.scatter(xs, ys, marker="o")
        for (n1, n2, xr, yr) in inters:
            ax.annotate(f"{n1}={n2}", xy=(xr, yr), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Parametric custom functions and intersections")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(args.png, dpi=150)
    plt.close(fig)
    print(f"[info] Plot saved to: {os.path.abspath(args.png)}")

    if args.intersections:
        pd.DataFrame(
            [{"func1": a, "func2": b, "x": x, "y": y} for (a, b, x, y) in inters]
        ).to_csv(args.intersections, index=False, float_format="%.12g")
        print(f"[info] Intersections saved to: {os.path.abspath(args.intersections)}")

    if args.monotonicity_report and args.check_monotonic:
        report_rows = [
            {k: v for k, v in row.items() if not k.endswith("_zh")}
            for row in monotonicity
        ]
        pd.DataFrame(report_rows).to_csv(args.monotonicity_report, index=False, float_format="%.12g")
        print(f"[info] Monotonicity report saved to: {os.path.abspath(args.monotonicity_report)}")
    elif args.monotonicity_report:
        print(f"[info] Monotonicity check disabled; skipped report: {os.path.abspath(args.monotonicity_report)}")

    print(f"[info] Detected {len(inters)} intersection(s).")
    for (a, b, xr, yr) in inters:
        print(f"  - {a} = {b} at x = {xr:.12g}, y = {yr:.12g}")

    if args.check_monotonic:
        print("[info] 單調性摘要：")
        for row in monotonicity:
            print(f"  - {row['name']}：{row['summary_zh']}")
    else:
        print("[info] 已停用單調性檢查。")


if __name__ == "__main__":
    main()
