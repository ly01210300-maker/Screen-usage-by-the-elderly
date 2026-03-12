# msm_msmgee_table2_tost.py
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.cov_struct import Exchangeable

# === 新增：TOST 相关 ===
from dataclasses import dataclass
from typing import Tuple, List
from scipy.stats import norm

# ======================
# 1) 配置
# ======================
DATA_FILE = r"C:\Users\jinjh\Desktop\调研2\CHARLS\output_standardized(3)(1).xlsx"

RENAME_MAP = {
    "ID": "ID",
    "wave": "wave",
    "总认知得分new29": "new29",
    "new29": "new29",
    "AST": "AST",
    "PST": "PST",
    "age (年龄)": "age",
    "age": "age",
    "ragender (性别)": "ragender",
    "ragender": "ragender",
    "raeducl (教育统一分类)": "raeducl",
    "raeducl": "raeducl",
    "hrural (居住在农村或城市)": "hrural",
    "hukou": "hrural",
    "income_total": "income_total",
    "疾病总数_fillna0": "chronicnum",
    "chronicnum": "chronicnum",
    "cesd10 (心理健康(30分,越大越差))": "cesd",
    "cesd": "cesd",
    "drink_score": "drink_score",
    "smoke_score": "smoke_score",
    "sleep_score": "sleep_score",
    "phy_actb (是否每周中等或者剧烈身体活动)": "pa_weekly",
    "社交参与程度总分": "social",
    "total_cognition": "total_cognition",
}

ID_COL = "ID"
WAVE_COL = "wave"
OUTCOME = "new29"
EXPOSURES = ["AST", "PST"]

BASELINE_COVS = ["age", "ragender", "raeducl", "hrural", "income_total", "chronicnum", "total_cognition"]
TIMEVARY_COVS = ["cesd", "drink_score", "smoke_score", "sleep_score", "pa_weekly", "social"]

# 稳定化权重截断
TRUNC_LO = 0.01
TRUNC_HI = 0.99

RESULT_DIR = "因果效应估计表（tost检验）"
os.makedirs(RESULT_DIR, exist_ok=True)

# 输出文件
OUT_CSV  = os.path.join(RESULT_DIR, "Table2_MSM_GEE_effects.csv")
OUT_XLSX = os.path.join(RESULT_DIR, "Table2_MSM_GEE_effects.xlsx")
OUT_TOST_CSV  = os.path.join(RESULT_DIR, "Table2_TOST_PST.csv")
OUT_TOST_XLSX = os.path.join(RESULT_DIR, "Table2_TOST_PST.xlsx")
OUT_FIG = os.path.join(RESULT_DIR, "Table2_MSM_TOST.png")

# ======================
# 2) 基础函数
# ======================
def read_and_rename(filepath):
    df = pd.read_excel(filepath)
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})
    for c in [ID_COL, WAVE_COL]:
        if c not in df.columns:
            raise ValueError(f"缺少关键列：{c}")
    return df

def simple_impute_inplace(df, cols):
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df
    imp = SimpleImputer(strategy="median")
    df[cols] = imp.fit_transform(df[cols])
    return df

def fit_multinomial_ps(df_sub, exposure, features):
    y = df_sub[exposure]
    mask = ~y.isna()
    if mask.sum() == 0:
        return pd.Series(0.0, index=df_sub.index), pd.DataFrame(index=df_sub.index)

    y = y.loc[mask].astype(int)
    X = df_sub.loc[mask, [c for c in features if c in df_sub.columns]].astype(float)

    uniq = np.unique(y.values)
    if len(uniq) == 1:
        cls = uniq[0]
        p_obs = pd.Series(0.0, index=df_sub.index)
        p_obs.loc[mask & (df_sub[exposure] == cls)] = 1.0
        prob_df = pd.DataFrame(0.0, index=df_sub.index, columns=[f"p_{exposure}_{cls}"])
        prob_df.loc[p_obs == 1.0, f"p_{exposure}_{cls}"] = 1.0
        return p_obs, prob_df

    pipe = make_pipeline(SimpleImputer(strategy="median"),
                         StandardScaler(),
                         LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=400))
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)
    classes = pipe.named_steps['logisticregression'].classes_

    prob_cols = [f"p_{exposure}_{c}" for c in classes]
    prob_df = pd.DataFrame(0.0, index=df_sub.index, columns=prob_cols)
    prob_df.loc[mask, prob_cols] = probs

    p_obs = pd.Series(np.nan, index=df_sub.index)
    for i, cls in enumerate(classes):
        col = f"p_{exposure}_{cls}"
        idx = mask & (df_sub[exposure] == cls)
        p_obs.loc[idx] = prob_df.loc[idx, col]
    return p_obs.fillna(0.0), prob_df

# ======================
# 3) Stabilized IPTW × IPCW
# ======================
def construct_weights(df_all):
    # 仅在 wave4/5 上评估；保留 df_all 用于 IPCW
    df = df_all[df_all[WAVE_COL].isin([4, 5])].copy()

    # 中位数插补
    all_covs = sorted(set(BASELINE_COVS + TIMEVARY_COVS))
    simple_impute_inplace(df, all_covs)

    # 标记
    df["is_w4"] = (df[WAVE_COL] == 4)
    df["is_w5"] = (df[WAVE_COL] == 5)

    # ---- AST stabilized weights ----
    df["sw_ast_t"] = 1.0
    sub4 = df[df["is_w4"]].copy()
    if len(sub4):
        p_obs_ast4, _ = fit_multinomial_ps(sub4, "AST", BASELINE_COVS)
        marg4 = sub4["AST"].value_counts(normalize=True).to_dict()
        p_num_ast4 = sub4["AST"].map(marg4).fillna(0.0)
        df.loc[sub4.index, "sw_ast_t"] = p_num_ast4.values / (p_obs_ast4.values + 1e-8)

    sub5 = df[df["is_w5"]].copy()
    if len(sub5):
        ast_lag = df[df["is_w4"]].set_index(ID_COL)["AST"].rename("AST_lag")
        sub5 = sub5.join(ast_lag, on=ID_COL)
        feat_denom = [c for c in BASELINE_COVS if c in df.columns] + \
                     (["AST_lag"] if "AST_lag" in sub5.columns else []) + \
                     [c for c in TIMEVARY_COVS if c in df.columns]
        p_obs_ast5, _ = fit_multinomial_ps(sub5, "AST", feat_denom)
        if "AST_lag" in sub5.columns and sub5["AST_lag"].notna().any():
            p_num_ast5, _ = fit_multinomial_ps(sub5, "AST", ["AST_lag"])
        else:
            m = sub5["AST"].value_counts(normalize=True).to_dict()
            p_num_ast5 = sub5["AST"].map(m).fillna(0.0)
        df.loc[sub5.index, "sw_ast_t"] = p_num_ast5.values / (p_obs_ast5.values + 1e-8)

    df["sw_ast"] = df.groupby(ID_COL)["sw_ast_t"].transform("prod").replace([np.inf, -np.inf], np.nan).fillna(1.0)

    # ---- PST stabilized weights ----
    df["sw_pst_t"] = 1.0
    sub4 = df[df["is_w4"]].copy()
    if len(sub4):
        p_obs_pst4, _ = fit_multinomial_ps(sub4, "PST", BASELINE_COVS)
        marg4 = sub4["PST"].value_counts(normalize=True).to_dict()
        p_num_pst4 = sub4["PST"].map(marg4).fillna(0.0)
        df.loc[sub4.index, "sw_pst_t"] = p_num_pst4.values / (p_obs_pst4.values + 1e-8)

    sub5 = df[df["is_w5"]].copy()
    if len(sub5):
        pst_lag = df[df["is_w4"]].set_index(ID_COL)["PST"].rename("PST_lag")
        sub5 = sub5.join(pst_lag, on=ID_COL)
        feat_denom = [c for c in BASELINE_COVS if c in df.columns] + \
                     (["PST_lag"] if "PST_lag" in sub5.columns else []) + \
                     [c for c in TIMEVARY_COVS if c in df.columns]
        p_obs_pst5, _ = fit_multinomial_ps(sub5, "PST", feat_denom)
        if "PST_lag" in sub5.columns and sub5["PST_lag"].notna().any():
            p_num_pst5, _ = fit_multinomial_ps(sub5, "PST", ["PST_lag"])
        else:
            m = sub5["PST"].value_counts(normalize=True).to_dict()
            p_num_pst5 = sub5["PST"].map(m).fillna(0.0)
        df.loc[sub5.index, "sw_pst_t"] = p_num_pst5.values / (p_obs_pst5.values + 1e-8)

    df["sw_pst"] = df.groupby(ID_COL)["sw_pst_t"].transform("prod").replace([np.inf, -np.inf], np.nan).fillna(1.0)

    # ---- IPCW ----
    has5 = df[df["is_w5"]].set_index(ID_COL)[OUTCOME].notna().astype(int).rename("obs5")
    obs = df[[ID_COL]].drop_duplicates().set_index(ID_COL).join(has5).fillna(0).reset_index()

    base3 = df_all[df_all[WAVE_COL] == 3].set_index(ID_COL)[[c for c in BASELINE_COVS if c in df_all.columns]]
    tv4   = df_all[df_all[WAVE_COL] == 4].set_index(ID_COL)[[c for c in TIMEVARY_COVS if c in df_all.columns] + [e for e in EXPOSURES if e in df_all.columns]]
    obs = obs.set_index(ID_COL).join(base3).join(tv4)

    y = obs["obs5"].astype(int).values
    feat_denom = [c for c in BASELINE_COVS + TIMEVARY_COVS + EXPOSURES if c in obs.columns]
    if len(np.unique(y)) < 2:
        p_denom = np.full(len(obs), y.mean()); p_num = np.full(len(obs), y.mean())
    else:
        Xd = obs[feat_denom].astype(float)
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300))
        pipe.fit(Xd, y)
        p_denom = pipe.predict_proba(Xd)[:, 1]

        feat_num = [c for c in BASELINE_COVS if c in obs.columns]
        if len(feat_num) == 0:
            p_num = np.full(len(obs), y.mean())
        else:
            Xn = obs[feat_num].astype(float)
            pipe2 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300))
            pipe2.fit(Xn, y)
            p_num = pipe2.predict_proba(Xn)[:, 1]

    obs["sw_ipcw"] = (p_num + 1e-8) / (p_denom + 1e-8)
    df = df.merge(obs[["sw_ipcw"]], left_on=ID_COL, right_index=True, how="left")
    df["sw_ipcw"] = df["sw_ipcw"].fillna(1.0)

    # ---- 总权重：stabilized × 截断 × 归一 ----
    df["sw_total_raw"] = df["sw_ast"] * df["sw_pst"] * df["sw_ipcw"]
    lo, hi = df["sw_total_raw"].quantile([TRUNC_LO, TRUNC_HI])
    df["final_weight"] = df["sw_total_raw"].clip(lower=lo, upper=hi)
    df["final_weight"] = df["final_weight"] / df["final_weight"].mean()
    return df

# ======================
# 4) MSM（GEE）+ 导出 Table 2
# ======================
def fit_gee_msm(df, formula=None, weight_col="final_weight"):
    if formula is None:
        formula = f"{OUTCOME} ~ AST + PST + C({WAVE_COL})"
    model = GEE.from_formula(formula, groups=ID_COL, data=df,
                             family=Gaussian(), cov_struct=Exchangeable(),
                             weights=df[weight_col])
    return model.fit()

def build_table2(result, df_w):
    """从 GEE 拟合结果里抽取 AST、PST 的主效应，生成 Table 2"""
    ci = result.conf_int()
    params = result.params
    pvals = result.pvalues

    rows = []
    for exp in ["AST", "PST"]:
        if exp in params.index:
            beta = params[exp]
            lo, hi = ci.loc[exp].tolist()
            p = pvals[exp]
            rows.append({
                "Exposure": exp,
                "Beta": beta,
                "CI_low": lo,
                "CI_high": hi,
                "p_value": p
            })
    tbl = pd.DataFrame(rows)

    # 样本量信息
    n_obs = int(df_w.shape[0])                         # 观测行（波次×人）
    n_id  = int(df_w[ID_COL].nunique())               # 参与者人数
    tbl["n_obs"] = n_obs
    tbl["n_id"]  = n_id

    # 模型与权重摘要（脚注）
    w = df_w["final_weight"].dropna()
    note = (f"MSM–IPTW (stabilized, trunc[{TRUNC_LO:.2f},{TRUNC_HI:.2f}]) × IPCW; "
            f"GEE Gaussian, Exchangeable; outcome={OUTCOME}; "
            f"clusters={ID_COL}; waves=4/5; "
            f"weights mean={w.mean():.3f}, sd={w.std():.3f}, "
            f"min={w.min():.3f}, max={w.max():.3f}")
    tbl["Model_note"] = note
    return tbl

# ======================
# 5) TOST 等效性检验（自动从结果对象读取 Beta/SE）
# ======================
@dataclass
class TOSTResult:
    term: str
    beta: float
    se: float
    delta: float
    alpha: float
    z_greater: float
    p_greater: float
    z_less: float
    p_less: float
    p_tost: float
    ci90_low: float
    ci90_high: float
    equivalent: bool

def tost_from_result(res, term: str, delta: float, alpha: float = 0.05) -> TOSTResult:
    """从 statsmodels 结果对象 res 读取 term（如 'PST'）的系数与SE并做 TOST"""
    if term not in res.params.index:
        raise KeyError(f"模型中找不到系数：{term}")
    beta = float(res.params[term])
    se   = float(res.bse[term])
    if se <= 0:
        raise ValueError("标准误必须为正数。")
    if delta <= 0:
        raise ValueError("delta（等效边界）必须为正数。")

    # 两个单侧检验
    z_greater = (beta + delta) / se          # H0: beta <= -delta
    p_greater = 1 - norm.cdf(z_greater)
    z_less    = (beta - delta) / se          # H0: beta >= +delta
    p_less    = norm.cdf(z_less)

    # 90% CI（alpha=0.05 -> 90%CI）
    z_alpha   = norm.ppf(1 - alpha)
    ci90_low  = beta - z_alpha * se
    ci90_high = beta + z_alpha * se

    p_tost = max(p_greater, p_less)          # 通常取较大者作为 TOST p 值
    equivalent = (p_greater < alpha) and (p_less < alpha)

    return TOSTResult(term, beta, se, delta, alpha, z_greater, p_greater, z_less, p_less, p_tost, ci90_low, ci90_high, equivalent)

def build_tost_table(res, terms: List[str], deltas: List[float], alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for t in terms:
        for d in deltas:
            out = tost_from_result(res, t, d, alpha)
            rows.append({
                "Term": out.term,
                "Beta": out.beta,
                "SE": out.se,
                "Delta": out.delta,
                "Alpha": out.alpha,
                "p(beta > -δ)": out.p_greater,
                "p(beta < +δ)": out.p_less,
                "p_TOST(max)": out.p_tost,
                "90%CI_low": out.ci90_low,
                "90%CI_high": out.ci90_high,
                "Equivalent?": "Yes" if out.equivalent else "No"
            })
    return pd.DataFrame(rows)

# ======================
# 6) 结果可视化
# ======================
def plot_results(table2: pd.DataFrame, tost_df: pd.DataFrame, fig_path: str):
    """把 MSM 主效应与 TOST 结果绘制在同一个图中保存到 fig_path。"""
    if table2 is None or table2.empty:
        print("Table2 结果为空，跳过绘图。")
        return

    has_tost = isinstance(tost_df, pd.DataFrame) and (not tost_df.empty)
    if has_tost:
        fig, axes = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={'height_ratios': [1.0, 1.3]})
        ax1, ax2 = axes
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8, 4))
        ax2 = None

    # --- MSM 主效应（Table2）的 95% CI
    tbl = table2.reset_index(drop=True).copy()
    betas = tbl['Beta'].astype(float).values
    ci_low = tbl['CI_low'].astype(float).values
    ci_high = tbl['CI_high'].astype(float).values
    y_pos = np.arange(len(tbl))
    xerr = np.vstack([
        np.maximum(betas - ci_low, 0.0),
        np.maximum(ci_high - betas, 0.0)
    ])
    ax1.errorbar(betas, y_pos, xerr=xerr, fmt='o', color='#1f77b4',
                 ecolor='#1f77b4', capsize=4, markersize=6)
    ax1.axvline(0, color='0.5', linestyle='--', linewidth=1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(tbl['Exposure'])
    ax1.set_xlabel('β 对 new29 的影响 (95% CI)')
    ax1.set_title('MSM-GEE 主效应')
    ax1.grid(axis='x', linestyle=':', color='0.85')

    eff_min = float(np.min(ci_low))
    eff_max = float(np.max(ci_high))
    span = eff_max - eff_min if eff_max > eff_min else 1.0
    pad = span * 0.15
    ax1.set_xlim(eff_min - pad, eff_max + pad)

    # --- TOST 结果（若存在）
    if has_tost and ax2 is not None:
        ost = tost_df.sort_values(['Term', 'Delta']).reset_index(drop=True).copy()
        y2 = np.arange(len(ost))
        records = ost.to_dict('records')
        labels = [f"{row['Term']} (δ={row['Delta']:.2f})" for row in records]

        ci90_low = ost['90%CI_low'].astype(float)
        ci90_high = ost['90%CI_high'].astype(float)
        max_delta = float(ost['Delta'].max()) if not ost.empty else 0.0
        min_window = min(float(ci90_low.min()), -max_delta)
        max_window = max(float(ci90_high.max()), max_delta)
        span2 = max_window - min_window if max_window > min_window else 1.0

        for idx, row in enumerate(records):
            beta = float(row['Beta'])
            ci_lo = float(row['90%CI_low'])
            ci_hi = float(row['90%CI_high'])
            delta = float(row['Delta'])
            color = '#2ca02c' if row['Equivalent?'] == 'Yes' else '#d62728'
            ax2.hlines(idx, -delta, delta, colors='#b8b8b8', linewidth=6, alpha=0.5)
            ax2.errorbar(beta, idx,
                         xerr=[[max(beta - ci_lo, 0.0)], [max(ci_hi - beta, 0.0)]],
                         fmt='o', color=color, ecolor=color, capsize=4, markersize=6)
            ax2.text(ci_hi + 0.02 * span2, idx, f"p_TOST={row['p_TOST(max)']:.3f}",
                     va='center', fontsize=9)

        ax2.axvline(0, color='0.5', linestyle='--', linewidth=1)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(labels)
        ax2.set_xlabel('β 对 new29 的影响 (90% CI)')
        ax2.set_title('PST 的 TOST 等效性')
        ax2.grid(axis='x', linestyle=':', color='0.85')
        pad2 = span2 * 0.15
        ax2.set_xlim(min_window - pad2, max_window + pad2)
        ax2.set_ylim(-0.5, len(ost) - 0.5)

    fig.suptitle('MSM 主效应 + TOST 结果 (单张图)', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('完成 已生成图:', fig_path)

# ======================
# 7) 主流程
# ======================
def main():
    global df_all  # 供 construct_weights 使用
    df_all = read_and_rename(DATA_FILE)
    df_w   = construct_weights(df_all)

    # MSM（GEE）主模型：与正文一致
    result = fit_gee_msm(df_w, formula=f"{OUTCOME} ~ AST + PST + C({WAVE_COL})")

    # === 表2（AST/PST 主效应）
    table2 = build_table2(result, df_w)
    table2.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    table2.to_excel(OUT_XLSX, index=False)
    print("完成 已生成:", OUT_CSV, "和", OUT_XLSX)
    print(table2)

    # === TOST：对 PST（可选也可加 AST）
    deltas = [0.10, 0.12, 0.15]                # 建议：主文固定一个δ=0.10，补充材料做灵敏度
    tost_df = build_tost_table(result, terms=["PST"], deltas=deltas, alpha=0.05)
    tost_df.to_csv(OUT_TOST_CSV, index=False, encoding="utf-8-sig")
    tost_df.to_excel(OUT_TOST_XLSX, index=False)

    print("\nTOST（PST 等效性）结果：")
    print(tost_df)

    # === 合并图形输出
    plot_results(table2, tost_df, OUT_FIG)

if __name__ == "__main__":
    main()
