# -*- coding: utf-8 -*-
"""
构建并拟合 SEM（wave4 暴露、wave5 并联中介、wave5 结局），
导出用于《8‑20最新版》Table 3 的出版就绪汇总表：
- Panel A: 结局(new*_w5)的结构路径表（含 β、SE、z、p、Bootstrap 95%CI、标准化β及其CI、Bootstrap p）
- Panel B: 效应分解（每个中介的 NIE、总间接、直接、总效应；未标准+标准化；Bootstrap 95%CI + p）
- Fit_Indices: χ²/df/p、CFI/TLI（截断至1.000）、RMSEA（含90%CI与pclose†，若安装scipy）、SRMR、AIC/BIC/N/Estimator/权重说明等
- Path_Coefficients: 全参数表（含 CI 与 Bootstrap p）
- Exposure_to_Mediators: AST/PST → 各中介的路径表
- Model_Info: 模型/数据元信息与标签映射

† pclose = Test of Close Fit: H0: RMSEA <= 0.05。需要 scipy.stats.ncx2；若未安装则置为 NaN。
"""

import argparse
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from semopy import Model, calc_stats

# 可选：RMSEA 90%CI 与 pclose 需要
try:
    from scipy.stats import ncx2
except Exception:
    ncx2 = None  # 没安装 scipy 时将跳过 RMSEA 90%CI 与 pclose 的计算

# -------------------------
# 默认参数
# -------------------------
DEFAULT_DATA_FILE = "output_standardized(3)(1).xlsx"
DEFAULT_OUT_XLSX = "Table3_SEM_parameter_summary.xlsx"
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 42
DEFAULT_OUTCOME = "new29"  # 可改为 new31 等（与数据列匹配）

# -------------------------
# 列名与显示名映射
# -------------------------
RENAME_MAP = {
    "ID": "ID", "wave": "wave",
    # 认知结局（支持 29 或 31；按 --outcome 选择）
    "总认知得分new29": "new29", "new29": "new29",
    "new31": "new31", "z_cog31": "new31", "总认知得分31": "new31",
    # 暴露
    "AST": "AST", "PST": "PST",
    # 协变量
    "age (年龄)": "age", "age": "age",
    "ragender (性别)": "ragender", "ragender": "ragender",
    "raeducl (教育统一分类)": "raeducl", "raeducl": "raeducl",
    "hrural (居住在农村或城市)": "hrural", "hukou": "hrural",
    "income_total": "income_total",
    "疾病总数_fillna0": "chronicnum", "chronicnum": "chronicnum",
    # 可能用到的中介
    "cesd10 (心理健康(30越大越差))": "cesd", "cesd": "cesd",
    "drink_score": "drink_score",
    "smoke_score": "smoke_score",
    "sleep_score": "sleep_score",
    "phy_actb (是否每周中等或者剧烈身体活动)": "pa_weekly",
    "社交参与程度总分": "social",
    "flonel": "flonel",
    "activity_score": "activity_score",
    "srh": "srh",
    "house": "house",
    "LI": "LI",
    "sisb": "sisb",
}

# 并联中介（wave5）
MEDIATORS = [
    "cesd", "sisb", "house", "LI", "social",
    "sleep_score", "drink_score", "flonel",
    "activity_score", "srh", "chronicnum"
]

# 基线协变量（wave4，作为所有中介与 Y 的协变量）
BASELINE_COVS = ["age", "ragender", "raeducl", "hrural", "income_total", "chronicnum"]

# 显示友好的中文标签
LABELS_ZH = {
    "new29": "认知分数",
    "new31": "认知分数（31分）",
    "AST": "主动屏幕使用",
    "PST": "被动屏幕使用",
    "cesd": "抑郁（CESD-10）",
    "sisb": "社会隔离（SISB）",
    "house": "家庭支持",
    "LI": "生活方式指数（LI）",
    "social": "社会参与",
    "sleep_score": "睡眠评分",
    "drink_score": "饮酒评分",
    "flonel": "孤独感",
    "activity_score": "身体活动评分",
    "srh": "自评健康",
    "chronicnum": "慢病计数",
    "age": "年龄",
    "ragender": "性别（男=1）",
    "raeducl": "教育",
    "hrural": "城乡（农村=1）",
    "income_total": "家庭总收入"
}

PARAM_COLUMN_RENAME = {
    "est": "Estimate",
    "Std. Err": "SE", "Std. Err.": "SE", "std_err": "SE", "se": "SE",
    "p-value": "p_value", "p_value": "p_value",
    "z-value": "z", "z": "z",
    "Est. Std": "Std_Estimate", "std_est": "Std_Estimate"
}

EXPOSURES = ("AST", "PST")


# -------------------------
# 工具函数
# -------------------------
def label_with_wave(var: str, wave: int) -> str:
    base = LABELS_ZH.get(var, var)
    return f"{base}（{var}_w{wave}）"


def sig_symbol(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "†"
    return ""


def boot_pvalue(series: pd.Series) -> float:
    """双侧 bootstrap p 值（基于符号）：2*min(P<=0, P>=0）"""
    s = series.dropna()
    if s.empty:
        return np.nan
    p_left = (s <= 0).mean()
    p_right = (s >= 0).mean()
    return float(min(1.0, 2.0 * min(p_left, p_right)))


def compute_ci(series: pd.Series, alpha=0.05) -> Tuple[float, float]:
    valid = series.dropna()
    if valid.empty:
        return np.nan, np.nan
    lo = float(np.quantile(valid, alpha / 2.0))
    hi = float(np.quantile(valid, 1 - alpha / 2.0))
    return lo, hi


def rmsea_ci_pclose(chisq: float, df: int, n: int, alpha: float = 0.10,
                    close_h0: float = 0.05) -> Tuple[float, float, float]:
    """
    计算 RMSEA 90%CI 与 pclose（需要 scipy）。
    RMSEA = sqrt( max( (chi2 - df) / (df*(N-1)), 0 ) )
    90%CI 通过非中心卡方分布求解（MacCallum, 1996）。
    pclose: H0: RMSEA <= close_h0。
    """
    if ncx2 is None or any(map(lambda x: x is None or np.isnan(x), [chisq, df, n])) or df <= 0:
        return np.nan, np.nan, np.nan

    N_eff = max(2, int(n) - 1)  # 避免除零
    # 解非中心参数下界和上界：P(Chi2(df, ncp) <= chisq) = [1 - alpha/2, alpha/2]
    target_low = 1 - alpha / 2.0
    target_high = alpha / 2.0

    def solve_ncp(target: float) -> float:
        # 二分法搜索 ncp ∈ [0, ncp_max]
        ncp_lo, ncp_hi = 0.0, max(1.0, chisq + 10.0 * df)
        for _ in range(60):
            mid = 0.5 * (ncp_lo + ncp_hi)
            cdf = ncx2.cdf(chisq, df, mid)
            if cdf < target:
                ncp_lo = mid
            else:
                ncp_hi = mid
        return 0.5 * (ncp_lo + ncp_hi)

    try:
        ncp_L = solve_ncp(target_low)
        ncp_U = solve_ncp(target_high)
        rmsea_L = (ncp_L / (df * N_eff)) ** 0.5
        rmsea_U = (ncp_U / (df * N_eff)) ** 0.5
        # pclose: H0: RMSEA <= close_h0 -> ncp0 = (close_h0^2)*df*(N-1)
        ncp0 = (close_h0 ** 2) * df * N_eff
        pclose = 1.0 - float(ncx2.cdf(chisq, df, ncp0))
        return float(rmsea_L), float(rmsea_U), float(pclose)
    except Exception:
        return np.nan, np.nan, np.nan


# -------------------------
# 数据读取/对齐
# -------------------------
def read_and_align(path: Path, outcome_col: str) -> pd.DataFrame:
    path = Path(path)
    df0 = pd.read_excel(path)
    df0 = df0.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df0.columns})

    required = {"ID", "wave", outcome_col, "AST", "PST"}
    if not required.issubset(df0.columns):
        missing = sorted(required - set(df0.columns))
        raise ValueError(f"缺少必要列: {missing}")

    w4 = df0[df0["wave"] == 4].copy()
    w5 = df0[df0["wave"] == 5].copy()

    w4_keep = ["ID", outcome_col, "AST", "PST"] + BASELINE_COVS
    w4_keep += [c for c in MEDIATORS if c in BASELINE_COVS]
    w5_keep = ["ID", outcome_col] + MEDIATORS

    w4_sel = w4[[c for c in w4_keep if c in w4.columns]].copy()
    w5_sel = w5[[c for c in w5_keep if c in w5.columns]].copy()

    w4_sel = w4_sel.loc[:, ~w4_sel.columns.duplicated()]
    w5_sel = w5_sel.loc[:, ~w5_sel.columns.duplicated()]

    w4_sel.rename(columns={c: f"{c}_w4" for c in w4_sel.columns if c != "ID"}, inplace=True)
    w5_sel.rename(columns={c: f"{c}_w5" for c in w5_sel.columns if c != "ID"}, inplace=True)

    merged = pd.merge(w4_sel, w5_sel, on="ID", how="inner")

    needed = {"AST_w4", "PST_w4", f"{outcome_col}_w4", f"{outcome_col}_w5"}
    needed.update({f"{m}_w5" for m in MEDIATORS if f"{m}_w5" in merged.columns})
    needed.update({f"{c}_w4" for c in BASELINE_COVS if f"{c}_w4" in merged.columns})

    cleaned = merged.dropna(subset=sorted(needed)).copy()
    return cleaned


# -------------------------
# 模型语法
# -------------------------
def build_sem_syntax(mediators: List[str], baseline_covs: List[str], outcome_col: str) -> str:
    parts = []
    cov_terms = "".join([f" + {c}_w4" for c in baseline_covs])

    # 中介方程：M_w5 ~ AST_w4 + PST_w4 + 协变量_w4
    for m in mediators:
        parts.append(f"{m}_w5 ~ a_{m}_AST*AST_w4 + a_{m}_PST*PST_w4" + cov_terms)

    # 结局方程：Y_w5 ~ 各中介 + AST/PST + 基线Y + 协变量_w4
    rhs = [f"b_{m}*{m}_w5" for m in mediators]
    rhs += ["c_AST*AST_w4", "c_PST*PST_w4", f"{outcome_col}_w4"]
    rhs += [f"{c}_w4" for c in baseline_covs]
    parts.append(f"{outcome_col}_w5 ~ " + " + ".join(rhs))

    # 中介两两相关（并联中介）
    for m1, m2 in itertools.combinations(mediators, 2):
        parts.append(f"{m1}_w5 ~~ {m2}_w5")

    return "\n".join(parts)


# -------------------------
# 参数表/Bootstrap
# -------------------------
def compute_param_table(model: Model) -> pd.DataFrame:
    params = model.inspect(std_est=True)
    params = params.rename(columns={k: v for k, v in PARAM_COLUMN_RENAME.items() if k in params.columns})
    if "name" not in params.columns:
        params["name"] = params.apply(lambda row: f"{row['lval']} {row['op']} {row['rval']}", axis=1)
    for col in ["Estimate", "SE", "z", "p_value", "Std_Estimate"]:
        if col not in params.columns:
            params[col] = np.nan
    columns = ["name", "lval", "op", "rval", "Estimate", "SE", "z", "p_value", "Std_Estimate"]
    return params[columns].copy()


def run_bootstrap(model: Model,
                  data: pd.DataFrame,
                  keys: List[str],
                  n_boot: int,
                  seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    返回：bs_unstd, bs_std, n_kept
    行为 bootstrap 次数；列为参数 key（优先 name，其次 lval op rval）。
    """
    if n_boot <= 0 or data.empty:
        return pd.DataFrame(columns=keys), pd.DataFrame(columns=keys), 0

    rng = np.random.default_rng(seed)
    boot_model = Model(model.description)
    records_unstd = []
    records_std = []
    kept = 0

    for _ in range(n_boot):
        idx = rng.integers(0, len(data), len(data))
        sample = data.iloc[idx].reset_index(drop=True)
        try:
            boot_model.fit(sample)
        except Exception:
            continue
        # 未标准
        df_u = boot_model.inspect()
        df_u = df_u.rename(columns={k: v for k, v in PARAM_COLUMN_RENAME.items() if k in df_u.columns})
        df_u["_key"] = df_u.apply(
            lambda row: row.get("name") if isinstance(row.get("name"), str) and row.get("name").strip()
            else f"{row['lval']} {row['op']} {row['rval']}", axis=1
        )
        s_u = df_u.set_index("_key")["Estimate"].reindex(keys)

        # 标准化
        df_s = boot_model.inspect(std_est=True)
        df_s = df_s.rename(columns={k: v for k, v in PARAM_COLUMN_RENAME.items() if k in df_s.columns})
        df_s["_key"] = df_s.apply(
            lambda row: row.get("name") if isinstance(row.get("name"), str) and row.get("name").strip()
            else f"{row['lval']} {row['op']} {row['rval']}", axis=1
        )
        s_s = df_s.set_index("_key")["Std_Estimate"].reindex(keys)

        if s_u.isna().all():
            continue

        records_unstd.append(s_u)
        records_std.append(s_s)
        kept += 1

    if kept == 0:
        return pd.DataFrame(columns=keys), pd.DataFrame(columns=keys), 0

    bs_unstd = pd.DataFrame(records_unstd, columns=keys)
    bs_std = pd.DataFrame(records_std, columns=keys)
    return bs_unstd, bs_std, kept


def enrich_with_boot(est_df: pd.DataFrame,
                     bs_unstd: pd.DataFrame,
                     bs_std: pd.DataFrame) -> pd.DataFrame:
    """为每条参数补充 bootstrap CI（未标准 & 标准化）与 bootstrap p 值（未标准）。"""
    keys = []
    for row in est_df.itertuples():
        key = getattr(row, "name", "").strip()
        if not key:
            key = f"{getattr(row, 'lval')} {getattr(row, 'op')} {getattr(row, 'rval')}"
        keys.append(key)

    # 未标准
    if not bs_unstd.empty:
        ci_l = []
        ci_h = []
        p_b = []
        for k in keys:
            s = bs_unstd[k] if k in bs_unstd.columns else pd.Series(dtype=float)
            lo, hi = compute_ci(s)
            ci_l.append(lo)
            ci_h.append(hi)
            p_b.append(boot_pvalue(s))
        est_df["CI_low_boot"] = ci_l
        est_df["CI_high_boot"] = ci_h
        est_df["p_boot"] = p_b
    else:
        est_df["CI_low_boot"] = np.nan
        est_df["CI_high_boot"] = np.nan
        est_df["p_boot"] = np.nan

    # 标准化
    if not bs_std.empty:
        std_l = []
        std_h = []
        for k in keys:
            s = bs_std[k] if k in bs_std.columns else pd.Series(dtype=float)
            lo, hi = compute_ci(s)
            std_l.append(lo)
            std_h.append(hi)
        est_df["Std_CI_low_boot"] = std_l
        est_df["Std_CI_high_boot"] = std_h
    else:
        est_df["Std_CI_low_boot"] = np.nan
        est_df["Std_CI_high_boot"] = np.nan

    return est_df


def compute_effects(est_df: pd.DataFrame,
                    bs_unstd: pd.DataFrame,
                    bs_std: pd.DataFrame,
                    mediators: List[str],
                    exposures: Tuple[str, str] = EXPOSURES) -> pd.DataFrame:
    """
    计算 NIE（分中介）、总间接、直接、总效应；同时给出未标准/标准化 的 CI 与 bootstrap p。
    """
    effect_rows = []

    # 索引：用 name 字段（语法里给每条关键路径都加了标签）
    param_est = dict(zip(est_df["name"], est_df["Estimate"]))
    param_std = dict(zip(est_df["name"], est_df.get("Std_Estimate", pd.Series(dtype=float))))

    for expo in exposures:
        # 各中介 NIE
        comp_reps_unstd = {}
        comp_reps_std = {}

        for m in mediators:
            a_key = f"a_{m}_{expo}"
            b_key = f"b_{m}"
            a = param_est.get(a_key, np.nan)
            b = param_est.get(b_key, np.nan)
            a_s = param_std.get(a_key, np.nan)
            b_s = param_std.get(b_key, np.nan)

            ind_est = a * b if np.isfinite(a) and np.isfinite(b) else np.nan
            ind_std = a_s * b_s if np.isfinite(a_s) and np.isfinite(b_s) else np.nan

            if not bs_unstd.empty and a_key in bs_unstd.columns and b_key in bs_unstd.columns:
                s = bs_unstd[a_key] * bs_unstd[b_key]
                lo, hi = compute_ci(s)
                p_b = boot_pvalue(s)
                comp_reps_unstd[m] = s
            else:
                lo = hi = p_b = np.nan

            if not bs_std.empty and a_key in bs_std.columns and b_key in bs_std.columns:
                s_std = bs_std[a_key] * bs_std[b_key]
                lo_s, hi_s = compute_ci(s_std)
                comp_reps_std[m] = s_std
            else:
                lo_s = hi_s = np.nan

            effect_rows.append({
                "Exposure": expo,
                "Component": f"NIE via {m}",
                "Estimate": ind_est, "CI_low": lo, "CI_high": hi, "p_boot": p_b,
                "Std_Estimate": ind_std, "Std_CI_low": lo_s, "Std_CI_high": hi_s
            })

        # 总间接
        if comp_reps_unstd:
            sum_series = pd.concat(list(comp_reps_unstd.values()), axis=1).sum(axis=1, min_count=1)
            lo_sum, hi_sum = compute_ci(sum_series)
            p_sum = boot_pvalue(sum_series)
            tot_ind_est = sum([r["Estimate"] for r in effect_rows if r["Exposure"] == expo and r["Component"].startswith("NIE") if np.isfinite(r["Estimate"])])
        else:
            lo_sum = hi_sum = p_sum = np.nan
            tot_ind_est = np.nan

        if comp_reps_std:
            sum_series_std = pd.concat(list(comp_reps_std.values()), axis=1).sum(axis=1, min_count=1)
            lo_sum_s, hi_sum_s = compute_ci(sum_series_std)
            tot_ind_std = np.nansum([r["Std_Estimate"] for r in effect_rows if r["Exposure"] == expo and r["Component"].startswith("NIE")])
        else:
            lo_sum_s = hi_sum_s = np.nan
            tot_ind_std = np.nan

        effect_rows.append({
            "Exposure": expo, "Component": "Total Indirect",
            "Estimate": tot_ind_est, "CI_low": lo_sum, "CI_high": hi_sum, "p_boot": p_sum,
            "Std_Estimate": tot_ind_std, "Std_CI_low": lo_sum_s, "Std_CI_high": hi_sum_s
        })

        # 直接效应
        c_key = f"c_{expo}"
        c_est = param_est.get(c_key, np.nan)
        c_std = param_std.get(c_key, np.nan)

        if not bs_unstd.empty and c_key in bs_unstd.columns:
            s_dir = bs_unstd[c_key]
            lo_d, hi_d = compute_ci(s_dir)
            p_d = boot_pvalue(s_dir)
        else:
            lo_d = hi_d = p_d = np.nan

        if not bs_std.empty and c_key in bs_std.columns:
            s_dir_s = bs_std[c_key]
            lo_ds, hi_ds = compute_ci(s_dir_s)
        else:
            lo_ds = hi_ds = np.nan

        effect_rows.append({
            "Exposure": expo, "Component": "Direct",
            "Estimate": c_est, "CI_low": lo_d, "CI_high": hi_d, "p_boot": p_d,
            "Std_Estimate": c_std, "Std_CI_low": lo_ds, "Std_CI_high": hi_ds
        })

        # 总效应
        if comp_reps_unstd and c_key in bs_unstd.columns:
            s_tot = sum_series + bs_unstd[c_key]
            lo_t, hi_t = compute_ci(s_tot)
            p_t = boot_pvalue(s_tot)
        elif comp_reps_unstd:
            s_tot = sum_series
            lo_t, hi_t = compute_ci(s_tot)
            p_t = boot_pvalue(s_tot)
        elif c_key in bs_unstd.columns:
            s_tot = bs_unstd[c_key]
            lo_t, hi_t = compute_ci(s_tot)
            p_t = boot_pvalue(s_tot)
        else:
            lo_t = hi_t = p_t = np.nan

        tot_est = (tot_ind_est if np.isfinite(tot_ind_est) else 0.0) + (c_est if np.isfinite(c_est) else 0.0)
        tot_est = tot_est if np.isfinite(tot_est) else np.nan

        if comp_reps_std and c_key in bs_std.columns:
            s_tot_s = sum_series_std + bs_std[c_key]
            lo_ts, hi_ts = compute_ci(s_tot_s)
        elif comp_reps_std:
            s_tot_s = sum_series_std
            lo_ts, hi_ts = compute_ci(s_tot_s)
        elif c_key in bs_std.columns:
            s_tot_s = bs_std[c_key]
            lo_ts, hi_ts = compute_ci(s_tot_s)
        else:
            lo_ts = hi_ts = np.nan

        tot_std = (tot_ind_std if np.isfinite(tot_ind_std) else 0.0) + (c_std if np.isfinite(c_std) else 0.0)
        tot_std = tot_std if np.isfinite(tot_std) else np.nan

        effect_rows.append({
            "Exposure": expo, "Component": "Total",
            "Estimate": tot_est, "CI_low": lo_t, "CI_high": hi_t, "p_boot": p_t,
            "Std_Estimate": tot_std, "Std_CI_low": lo_ts, "Std_CI_high": hi_ts
        })

    return pd.DataFrame(effect_rows)


# -------------------------
# 表格构建（Panel A/B + 其它）
# -------------------------
def build_panel_a_paths(est_df: pd.DataFrame, outcome_col: str,
                        mediators: List[str], covs: List[str]) -> pd.DataFrame:
    """Panel A：new*_w5 的结构路径（含 AST、PST、各中介、基线认知与协变量）"""
    y = f"{outcome_col}_w5"
    sub = est_df[(est_df["op"] == "~") & (est_df["lval"] == y)].copy()

    # 排序：AST,PST -> mediators -> baseline outcome -> covariates
    order = []
    order += [f"{e}_w4" for e in EXPOSURES]
    order += [f"{m}_w5" for m in mediators]
    order += [f"{outcome_col}_w4"]
    order += [f"{c}_w4" for c in covs]

    sub["__ord"] = sub["rval"].apply(lambda x: order.index(x) if x in order else len(order) + 999)
    sub = sub.sort_values("__ord").drop(columns="__ord")

    def pretty(x: str) -> str:
        if x.endswith("_w4"):
            return label_with_wave(x[:-3], 4)
        if x.endswith("_w5"):
            return label_with_wave(x[:-3], 5)
        return x

    out = sub.rename(columns={
        "rval": "预测变量（Predictor）",
        "Estimate": "β（未标准）",
        "SE": "标准误",
        "z": "z 值",
        "p_value": "p 值",
        "CI_low_boot": "95% CI 下限（bootstrap）",
        "CI_high_boot": "95% CI 上限（bootstrap）",
        "Std_Estimate": "β（标准化）",
        "Std_CI_low_boot": "标准化 95%CI 下限（bootstrap）",
        "Std_CI_high_boot": "标准化 95%CI 上限（bootstrap）",
        "p_boot": "p 值（bootstrap）",
    })
    out["预测变量（Predictor）"] = out["预测变量（Predictor）"].map(pretty)
    # 可选：显著性标记
    out["Sig"] = out["p 值"].apply(sig_symbol)
    return out[[
        "预测变量（Predictor）",
        "β（未标准）", "标准误", "z 值", "p 值",
        "95% CI 下限（bootstrap）", "95% CI 上限（bootstrap）",
        "β（标准化）", "标准化 95%CI 下限（bootstrap）", "标准化 95%CI 上限（bootstrap）",
        "p 值（bootstrap）", "Sig"
    ]]


def build_panel_b_effects(effects_df: pd.DataFrame, mediators: List[str]) -> pd.DataFrame:
    """Panel B：效应分解（NIE by mediator, Total Indirect, Direct, Total）"""
    rows = []
    name_map = {m: LABELS_ZH.get(m, m) for m in mediators}

    for expo in EXPOSURES:
        # 各中介 NIE
        sub = effects_df[(effects_df["Exposure"] == expo) & (effects_df["Component"].str.startswith("NIE"))].copy()
        sub["中介"] = sub["Component"].str.replace("NIE via ", "", regex=False).map(lambda m: f"{name_map.get(m, m)}（{m}_w5）")
        sub = sub.sort_values("中介")
        for r in sub.itertuples():
            rows.append({
                "暴露（Exposure）": LABELS_ZH.get(expo, expo) + f"（{expo}_w4）",
                "类型": f"NIE（{r.中介}）",
                "间接效应 β（未标准）": r.Estimate,
                "95% CI 下限（未标准）": r.CI_low,
                "95% CI 上限（未标准）": r.CI_high,
                "p 值（bootstrap，未标准）": r.p_boot,
                "间接效应 β（标准化）": r.Std_Estimate,
                "95% CI 下限（标准化）": r.Std_CI_low,
                "95% CI 上限（标准化）": r.Std_CI_high
            })

        # 汇总行
        for comp in ["Total Indirect", "Direct", "Total"]:
            r = effects_df[(effects_df["Exposure"] == expo) & (effects_df["Component"] == comp)].iloc[0]
            rows.append({
                "暴露（Exposure）": LABELS_ZH.get(expo, expo) + f"（{expo}_w4）",
                "类型": comp,
                "间接效应 β（未标准）": r.Estimate,
                "95% CI 下限（未标准）": r.CI_low,
                "95% CI 上限（未标准）": r.CI_high,
                "p 值（bootstrap，未标准）": r.p_boot,
                "间接效应 β（标准化）": r.Std_Estimate,
                "95% CI 下限（标准化）": r.Std_CI_low,
                "95% CI 上限（标准化）": r.Std_CI_high
            })

    out = pd.DataFrame(rows)
    # 可选排序：AST 在前，PST 在后；类型按 NIE... → Total Indirect → Direct → Total
    type_order = lambda t: (0 if t.startswith("NIE（") else (1 if t == "Total Indirect" else (2 if t == "Direct" else 3)))
    out["__expo"] = out["暴露（Exposure）"].apply(lambda x: 0 if "AST" in x or "主动" in x else 1)
    out["__type"] = out["类型"].apply(type_order)
    out = out.sort_values(["__expo", "__type", "类型"]).drop(columns=["__expo", "__type"])
    return out


def build_expo_to_mediator(est_df: pd.DataFrame, mediators: List[str]) -> pd.DataFrame:
    """AST/PST → 各中介路径表（便于附录或审稿复核）"""
    rows = []
    for m in mediators:
        for expo in EXPOSURES:
            key = f"a_{m}_{expo}"
            r = est_df[est_df["name"] == key]
            if r.empty:
                continue
            r = r.iloc[0].to_dict()
            rows.append({
                "中介（Mediator）": f"{LABELS_ZH.get(m, m)}（{m}_w5）",
                "暴露（Exposure）": LABELS_ZH.get(expo, expo) + f"（{expo}_w4）",
                "β（未标准）": r["Estimate"], "标准误": r["SE"], "z 值": r["z"], "p 值": r["p_value"],
                "95% CI 下限（bootstrap）": r.get("CI_low_boot", np.nan),
                "95% CI 上限（bootstrap）": r.get("CI_high_boot", np.nan),
                "β（标准化）": r.get("Std_Estimate", np.nan),
                "标准化 95%CI 下限（bootstrap）": r.get("Std_CI_low_boot", np.nan),
                "标准化 95%CI 上限（bootstrap）": r.get("Std_CI_high_boot", np.nan),
                "p 值（bootstrap）": r.get("p_boot", np.nan)
            })
    return pd.DataFrame(rows)


# -------------------------
# 拟合指标与模型信息
# -------------------------
def build_fit_indices(model: Model, data_sem: pd.DataFrame,
                      n_boot: int, seed: int) -> pd.DataFrame:
    stats = calc_stats(model).reset_index(drop=True)
    # 统一列名
    rename = {
        "DoF": "df", "dof": "df",
        "chi2": "chi2", "Chi2": "chi2", "X2": "chi2",
        "p-value": "p_value", "p_value": "p_value",
        "CFI": "CFI", "TLI": "TLI", "RMSEA": "RMSEA",
        "SRMR": "SRMR", "srmr": "SRMR",
        "AIC": "AIC", "BIC": "BIC", "LogLik": "LogLik", "logl": "LogLik"
    }
    stats = stats.rename(columns={k: v for k, v in rename.items() if k in stats.columns})
    row = stats.iloc[0].to_dict()

    # CFI/TLI 截断
    for k in ["CFI", "TLI"]:
        if k in row and pd.notna(row[k]):
            row[k] = float(min(1.0, row[k]))

    # RMSEA 90%CI + pclose（若可用）
    n = int(data_sem.shape[0])
    if "chi2" in row and "df" in row and "RMSEA" in row and pd.notna(row["chi2"]) and pd.notna(row["df"]):
        lo, hi, pclose = rmsea_ci_pclose(float(row["chi2"]), int(row["df"]), n)
        row["RMSEA_90CI_low"] = lo
        row["RMSEA_90CI_high"] = hi
        row["RMSEA_pclose"] = pclose
    else:
        row["RMSEA_90CI_low"] = np.nan
        row["RMSEA_90CI_high"] = np.nan
        row["RMSEA_pclose"] = np.nan

    row["N"] = n
    row["Estimator"] = "semopy default"  # 若你启用权重/稳健估计，可在此同步更新
    row["Bootstrap_Reps"] = n_boot
    row["Bootstrap_Seed"] = seed

    cols = ["df", "chi2", "p_value", "CFI", "TLI", "RMSEA", "RMSEA_90CI_low", "RMSEA_90CI_high",
            "RMSEA_pclose", "SRMR", "AIC", "BIC", "LogLik", "N", "Estimator", "Bootstrap_Reps", "Bootstrap_Seed"]
    return pd.DataFrame([{k: row.get(k, np.nan) for k in cols}])


# -------------------------
# 主流程
# -------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Table 3（SEM 参数汇总）生成器")
    parser.add_argument("--data", default=DEFAULT_DATA_FILE, help="输入的标准化 Excel 数据文件路径")
    parser.add_argument("--output", default=DEFAULT_OUT_XLSX, help="输出汇总 Excel 文件路径")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="bootstrap 次数 (>=0)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument("--outcome", default=DEFAULT_OUTCOME, help="结局列名（如 new29 / new31）")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"未找到数据文件: {data_path}")

    outcome_col = args.outcome
    np.random.seed(args.seed)

    # 读数
    data = read_and_align(data_path, outcome_col)
    mediators = [m for m in MEDIATORS if f"{m}_w5" in data.columns]
    covs = [c for c in BASELINE_COVS if f"{c}_w4" in data.columns]

    # 模型数据
    model_cols = [f"{m}_w5" for m in mediators]
    model_cols += ["AST_w4", "PST_w4", f"{outcome_col}_w4", f"{outcome_col}_w5"]
    model_cols += [f"{c}_w4" for c in covs]
    model_cols = [c for c in model_cols if c in data.columns]
    data_sem = data[model_cols].copy()

    # 模型语法与拟合
    model_syntax = build_sem_syntax(mediators, covs, outcome_col)
    model = Model(model_syntax)
    model.fit(data_sem)

    # 参数与 bootstrap
    params = compute_param_table(model)
    # 关键参数的“name”键（含 a_*/b_* / c_* 标签）
    keys = []
    for row in params.itertuples():
        k = getattr(row, "name", "").strip()
        if not k:
            k = f"{getattr(row, 'lval')} {getattr(row, 'op')} {getattr(row, 'rval')}"
        keys.append(k)

    bs_unstd, bs_std, kept = run_bootstrap(model, data_sem, keys, args.n_boot, args.seed)
    params = enrich_with_boot(params, bs_unstd, bs_std)

    # 效应分解
    effects_df = compute_effects(params, bs_unstd, bs_std, mediators, EXPOSURES)

    # 面板/附表
    panel_a = build_panel_a_paths(params, outcome_col, mediators, covs)
    panel_b = build_panel_b_effects(effects_df, mediators)
    expo2med = build_expo_to_mediator(params, mediators)
    fit_df = build_fit_indices(model, data_sem, args.n_boot, args.seed)

    # 模型信息与标签
    label_rows = []
    for v in set([outcome_col] + list(EXPOSURES) + mediators + covs):
        label_rows.append({"变量": v, "中文标签": LABELS_ZH.get(v, v)})
    model_info = pd.DataFrame({
        "项目": ["Outcome", "Exposures", "Mediators (w5)", "Covariates (w4)", "Bootstrap_Kept"],
        "内容": [
            f"{LABELS_ZH.get(outcome_col, outcome_col)}（{outcome_col}_w5）",
            ", ".join([LABELS_ZH.get(e, e) for e in EXPOSURES]),
            ", ".join([LABELS_ZH.get(m, m) for m in mediators]),
            ", ".join([LABELS_ZH.get(c, c) for c in covs]),
            kept
        ]
    })
    label_map = pd.DataFrame(label_rows).sort_values("变量")

    # 输出
    out_path = Path(args.output)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        panel_a.to_excel(writer, sheet_name="Table3_PanelA_Paths_to_Y", index=False)
        panel_b.to_excel(writer, sheet_name="Table3_PanelB_Effects", index=False)
        fit_df.to_excel(writer, sheet_name="Fit_Indices", index=False)
        params.to_excel(writer, sheet_name="Path_Coefficients", index=False)
        expo2med.to_excel(writer, sheet_name="Exposure_to_Mediators", index=False)
        model_info.to_excel(writer, sheet_name="Model_Info", index=False)
        label_map.to_excel(writer, sheet_name="Label_Mapping", index=False)

    print(f"[OK] 已保存：{out_path}")
    if args.n_boot <= 0:
        print("注意: 未执行 bootstrap，CI 与 p_boot 将为 NaN。")
    elif kept < args.n_boot:
        print(f"提示: bootstrap 收敛保留 {kept}/{args.n_boot} 次。")
    if ncx2 is None:
        print("提示: 未安装 scipy，RMSEA 90%CI 与 pclose 置为 NaN。")

if __name__ == "__main__":
    main()
