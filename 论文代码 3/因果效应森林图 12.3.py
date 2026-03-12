# absolute_causal_means_with_robustness.py
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import seaborn as sns

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors  # PSM 匹配用

from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.cov_struct import Exchangeable
import statsmodels.api as sm
import statsmodels.formula.api as smf

import matplotlib.pyplot as plt
from patsy import dmatrix
from pathlib import Path

# ======================
# 0) 基本配置 & 全局常量
# ======================

plt.rcParams["font.family"] = "Arial"
sns.set_theme(
    style="whitegrid",
    context="paper",
    font="Arial",
    font_scale=1.1,
    rc={
        "axes.linewidth": 1.2,
        "grid.linestyle": ":",
        "grid.color": "0.8",
    }
)

# ★ 数据文件路径（根据你自己电脑修改）
DATA_FILE = r"C:\Users\jinjh\Desktop\测试代码\output_standardized(3)(1).xlsx"

# 输出文件夹
OUTPUT_DIR = Path("因果效应森林图12.3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 主结果输出
OUT_MEAN_CSV_ALL = OUTPUT_DIR / "ACM_overall.csv"
OUT_MEAN_CSV_BAND = OUTPUT_DIR / "ACM_by_ageband.csv"
OUT_COEF_XLSX = OUTPUT_DIR / "ACM_main_coefficients.xlsx"

# 图像输出
FIG_MAIN_RESULTS = OUTPUT_DIR / "ACM_main_results_combined.png"
FIG_DIAG_WEIGHTS = OUTPUT_DIR / "ACM_diagnostic_weights_combined.png"
FIG_DIAG_LOVE = OUTPUT_DIR / "ACM_diagnostic_loveplots_combined.png"

# MSM 稳健性输出
OUT_MSM_SENS = OUTPUT_DIR / "ACM_sensitivity_MSM.csv"

# 四类稳健性分析输出
OUT_PSM_SUMMARY = OUTPUT_DIR / "PSM_summary.csv"
OUT_EVALUE_SUMMARY = OUTPUT_DIR / "Evalue_summary.csv"
OUT_NEGCONTROL_PREFIX = "NegativeControl_ACM_"  # 会加变量名
OUT_REVERSE_CAUSAL = OUTPUT_DIR / "ReverseCausality_ACM.csv"

# 汇总表
OUT_ROBUST_SUMMARY = OUTPUT_DIR / "Robustness_summary.csv"

# 负对照结局使用的变量（这里用慢性病数量）
NEGATIVE_CONTROL_VAR = "chronicnum"

# 列名映射
RENAME_MAP = {
    "ID": "ID", "wave": "wave",
    "总认知得分new29": "new29", "new29": "new29",
    "AST": "AST", "PST": "PST",
    "age (年龄)": "age", "age": "age",
    "ragender (性别)": "ragender", "ragender": "ragender",
    "raeducl (教育统一分类)": "raeducl", "raeducl": "raeducl",
    "hrural (居住在农村或城市)": "hrural", "hukou": "hrural",
    "income_total": "income_total",
    "疾病总数_fillna0": "chronicnum", "chronicnum": "chronicnum",
    "cesd10 (心理健康(30分,越大越差))": "cesd", "cesd": "cesd",
    "drink_score": "drink_score",
    "smoke_score": "smoke_score",
    "sleep_score": "sleep_score",
    "phy_actb (是否每周中等或者剧烈身体活动)": "pa_weekly",
    "社交参与程度总分": "social",
    "total_cognition": "total_cognition",
}

ID_COL, WAVE_COL = "ID", "wave"
OUTCOME = "new29_z"

# 主模型协变量设定
BASELINE_COVS = ["age", "ragender", "raeducl", "hrural",
                 "income_total", "chronicnum", "total_cognition"]
TIMEVARY_COVS = ["cesd", "drink_score", "smoke_score",
                 "sleep_score", "pa_weekly", "social"]

# MSM 主模型默认权重截断
TRUNC_LO, TRUNC_HI = 0.01, 0.99

GROUPS = [
    "low_activate_low_passive",
    "low_activate_high_passive",
    "high_activate_low_passive",
    "high_activate_high_passive"
]

GROUP_LABELS_FRIENDLY = [
    "Low ASU + Low PSU",
    "Low ASU + High PSU",
    "High ASU + Low PSU",
    "High ASU + High PSU"
]


# ======================
# 1) 数据与预处理
# ======================

def read_and_rename(path):
    df = pd.read_excel(path)
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    if "ID" not in df.columns or "wave" not in df.columns:
        raise ValueError("缺少 ID 或 wave 列。")
    return df


def simple_impute_inplace(df, cols):
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df
    imp = SimpleImputer(strategy="median")
    df[cols] = imp.fit_transform(df[cols])
    return df


def to_z_by_wave(df, score_col="new29", wave_col="wave", out_col="new29_z"):
    df[out_col] = df.groupby(wave_col)[score_col].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
    )
    return df


def create_interaction_groups(df):
    """
    把 AST、PST 分箱到 2×2 组合；阈值与主分析一致：
    AST: 0–3 / 4–6
    PST: 0–1 / 2
    """
    df = df.copy()
    df["AST_group"] = pd.cut(df["AST"], bins=[-1, 3, 6],
                             labels=["low_activate", "high_activate"])
    df["PST_group"] = pd.cut(df["PST"], bins=[-1, 1, 2],
                             labels=["low_passive", "high_passive"])
    conditions = [
        (df["AST_group"] == "low_activate") & (df["PST_group"] == "low_passive"),
        (df["AST_group"] == "low_activate") & (df["PST_group"] == "high_passive"),
        (df["AST_group"] == "high_activate") & (df["PST_group"] == "low_passive"),
        (df["AST_group"] == "high_activate") & (df["PST_group"] == "high_passive"),
    ]
    df["interaction_group"] = np.select(conditions, GROUPS, default=None).astype("object")
    return df


# ======================
# 2) 倾向/可观测性模型工具
# ======================

def _fit_multinomial(df_sub, y_col, feat_cols):
    """
    多分类逻辑回归，返回观测类别的概率 p_obs（分母）
    """
    y = df_sub[y_col]
    mask = y.notna()
    if mask.sum() == 0:
        return pd.Series(0.0, index=df_sub.index)

    X = df_sub.loc[mask, [c for c in feat_cols if c in df_sub.columns]].copy()
    cat_cols = list(X.select_dtypes(include=["object", "category"]).columns)
    num_cols = [c for c in X.columns if c not in cat_cols]

    transformers = []
    if num_cols:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"),
                                                  StandardScaler()), num_cols))
    if cat_cols:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                  OneHotEncoder(handle_unknown="ignore")), cat_cols))
    pre = ColumnTransformer(transformers=transformers) if transformers else "passthrough"

    pipe = Pipeline(steps=[
        ("pre", pre),
        ("clf", LogisticRegression(multi_class="multinomial",
                                   solver="lbfgs", max_iter=500))
    ])

    y_enc = pd.Categorical(y.loc[mask])
    pipe.fit(X, y_enc.codes)
    prob = pipe.predict_proba(X)
    p_obs = pd.Series(np.nan, index=df_sub.index)
    p_obs.loc[mask] = prob[np.arange(len(y_enc)), y_enc.codes]
    return p_obs.fillna(0.0)


# ======================
# 3) MSM 权重构造（支持不同截断/协变量集/IPCW）
# ======================

def construct_weights(df_all,
                      trunc_lo=TRUNC_LO,
                      trunc_hi=TRUNC_HI,
                      use_ipcw=True,
                      covset="main"):
    """
    covset:
      - "main": 使用 BASELINE_COVS + TIMEVARY_COVS
      - "baseline_only": 只使用 BASELINE_COVS，不使用随时间变化协变量
    """
    # 1) 选择协变量集
    if covset == "main":
        base_covs = [c for c in BASELINE_COVS if c in df_all.columns]
        tv_covs = [c for c in TIMEVARY_COVS if c in df_all.columns]
    elif covset == "baseline_only":
        base_covs = [c for c in BASELINE_COVS if c in df_all.columns]
        tv_covs = []
    else:
        raise ValueError(f"Unknown covset: {covset}")

    # 2) 仅保留 wave4/5 并构造 Z 分
    df = df_all[df_all[WAVE_COL].isin([4, 5])].copy()
    df = to_z_by_wave(df, score_col="new29",
                      wave_col=WAVE_COL, out_col=OUTCOME)

    # 中位数插补
    all_covs = sorted(set(base_covs + tv_covs +
                          ["AST", "PST", "new29", "total_cognition"]))
    simple_impute_inplace(df, [c for c in all_covs if c in df.columns])

    # 生成 2×2 组合
    df = create_interaction_groups(df)

    # 标记 wave
    df["is_w4"] = (df[WAVE_COL] == 4).astype(int)
    df["is_w5"] = (df[WAVE_COL] == 5).astype(int)

    # ------------ IPTW for treatment ------------
    df["sw_t"] = 1.0

    # wave4：分母用 baseline covs
    sub4 = df[df["is_w4"] == 1].copy()
    if len(sub4):
        p_denom4 = _fit_multinomial(sub4, "interaction_group", base_covs)
        marg4 = sub4["interaction_group"].value_counts(normalize=True).to_dict()
        p_num4 = sub4["interaction_group"].map(marg4).fillna(0.0)
        df.loc[sub4.index, "sw_t"] = (p_num4.values) / (p_denom4.values + 1e-8)

    # wave5：分母用 baseline + lag interaction + lag time-varying
    sub5 = df[df["is_w5"] == 1].copy()
    if len(sub5):
        inter_lag = df[df["is_w4"] == 1].set_index(ID_COL)["interaction_group"].rename("interaction_lag")
        sub5 = sub5.join(inter_lag, on=ID_COL)

        cols_tv4 = [c for c in tv_covs if c in df.columns]
        tv4 = df[df["is_w4"] == 1].set_index(ID_COL)[cols_tv4]
        tv4 = tv4.add_suffix("_lag")
        sub5 = sub5.join(tv4, on=ID_COL)

        feat_den5 = []
        feat_den5 += base_covs
        if "interaction_lag" in sub5.columns:
            feat_den5.append("interaction_lag")
        feat_den5 += [c + "_lag" for c in tv_covs if c + "_lag" in sub5.columns]

        p_denom5 = _fit_multinomial(sub5, "interaction_group", feat_den5)

        # 分子：只用 lag interaction（或边际分布兜底）
        if "interaction_lag" in sub5.columns and sub5["interaction_lag"].notna().any():
            p_num5 = _fit_multinomial(sub5, "interaction_group", ["interaction_lag"])
        else:
            marg5 = sub5["interaction_group"].value_counts(normalize=True).to_dict()
            p_num5 = sub5["interaction_group"].map(marg5).fillna(0.0)

        df.loc[sub5.index, "sw_t"] = (p_num5.values) / (p_denom5.values + 1e-8)

    # 累乘
    df["sw_iptw"] = df.groupby(ID_COL)["sw_t"].transform("prod") \
        .replace([np.inf, -np.inf], np.nan).fillna(1.0)

    # ------------ IPCW for censoring ------------
    if use_ipcw:
        has5 = df[df["is_w5"] == 1].set_index(ID_COL)[OUTCOME].notna().astype(int).rename("obs5")
        obs = df[[ID_COL]].drop_duplicates().set_index(ID_COL).join(has5).fillna(0).reset_index()

        # wave3 baseline covariates
        base3 = df_all[df_all[WAVE_COL] == 3].set_index(ID_COL)[base_covs]
        cols_ipcw_tv4 = [c for c in tv_covs if c in df.columns]
        tv4 = df[df["is_w4"] == 1].set_index(ID_COL)[cols_ipcw_tv4 + ["interaction_group"]]

        obs = obs.set_index(ID_COL).join(base3).join(tv4)
        y = obs["obs5"].astype(int).values

        feat_denom = [c for c in base_covs + tv_covs + ["interaction_group"]
                      if c in obs.columns]

        if len(np.unique(y)) < 2:
            p_denom = np.full(len(obs), y.mean())
            p_num = np.full(len(obs), y.mean())
        else:
            Xd = obs[feat_denom].copy()
            for c in Xd.select_dtypes(include="object").columns:
                Xd[c] = pd.Categorical(Xd[c]).codes
            pipe = make_pipeline(SimpleImputer(strategy="median"),
                                 StandardScaler(),
                                 LogisticRegression(max_iter=400))
            pipe.fit(Xd, y)
            p_denom = pipe.predict_proba(Xd)[:, 1]

            feat_num = [c for c in base_covs if c in obs.columns]
            if len(feat_num) == 0:
                p_num = np.full(len(obs), y.mean())
            else:
                Xn = obs[feat_num].copy()
                for c in Xn.select_dtypes(include="object").columns:
                    Xn[c] = pd.Categorical(Xn[c]).codes
                pipe2 = make_pipeline(SimpleImputer(strategy="median"),
                                      StandardScaler(),
                                      LogisticRegression(max_iter=400))
                pipe2.fit(Xn, y)
                p_num = pipe2.predict_proba(Xn)[:, 1]

        obs["sw_ipcw"] = (p_num + 1e-8) / (p_denom + 1e-8)
        df = df.merge(obs[["sw_ipcw"]], left_on=ID_COL,
                      right_index=True, how="left")
        df["sw_ipcw"] = df["sw_ipcw"].fillna(1.0)
    else:
        df["sw_ipcw"] = 1.0

    # ------------ 最终权重：截断 + 归一 ------------
    df["w_raw"] = df["sw_iptw"] * df["sw_ipcw"]
    lo, hi = df["w_raw"].quantile([trunc_lo, trunc_hi])
    df["final_weight"] = df["w_raw"].clip(lower=lo, upper=hi)
    df["final_weight"] = df["final_weight"] / df["final_weight"].mean()

    # 分类顺序
    df["interaction_group"] = pd.Categorical(
        df["interaction_group"], categories=GROUPS, ordered=True
    )
    return df


# ======================
# 4) GEE + 绝对因果均值
# ======================

def fit_gee_wave5(df_w):
    sub = df_w[df_w["is_w5"] == 1].copy()
    model = GEE.from_formula(
        f"{OUTCOME} ~ C(interaction_group)",
        groups=ID_COL, data=sub,
        family=Gaussian(), cov_struct=Exchangeable(),
        weights=sub["final_weight"]
    )
    res = model.fit()
    return res, sub


def summarize_main_coeffs(res, alpha=0.05):
    params = res.params
    bse = res.bse
    zvalues = getattr(res, "zvalues", None)
    if zvalues is None:
        zvalues = params / bse
    zvalues = pd.Series(zvalues, index=params.index)
    pvalues = res.pvalues
    ci = res.conf_int(alpha=alpha)
    ci.columns = ["ci_lo", "ci_hi"]

    label_map = {"Intercept": f"Intercept (mean for {GROUPS[0]})"}
    for g in GROUPS[1:]:
        term = f"C(interaction_group)[T.{g}]"
        label_map[term] = f"Difference vs {GROUPS[0]}: {g}"

    df = pd.DataFrame({
        "term": params.index,
        "term_label": [label_map.get(idx, idx) for idx in params.index],
        "estimate": params.values,
        "se": bse.values,
        "z": zvalues.loc[params.index].values,
        "pvalue": pvalues.loc[params.index].values,
        "ci_lo": ci.loc[params.index, "ci_lo"].values,
        "ci_hi": ci.loc[params.index, "ci_hi"].values,
    })
    return df


def extract_absolute_means(res):
    """
    从 GEE 结果中计算四组的“绝对因果均值”及95%CI
    """
    beta = res.params
    cov = res.cov_params()
    rows = []

    # 参考组（LL）
    mu0 = float(beta.get("Intercept", np.nan))
    var0 = float(cov.loc["Intercept", "Intercept"]) if "Intercept" in cov.index else np.nan
    se0 = float(np.sqrt(max(var0, 0))) if np.isfinite(var0) else np.nan
    rows.append({
        "group": GROUPS[0],
        "mean": mu0,
        "lo": mu0 - 1.96 * se0,
        "hi": mu0 + 1.96 * se0,
        "se": se0
    })

    # 其他三组
    for g in GROUPS[1:]:
        pname = f"C(interaction_group)[T.{g}]"
        if pname in beta.index and "Intercept" in beta.index:
            mu = float(beta["Intercept"] + beta[pname])
            var = float(
                cov.loc["Intercept", "Intercept"]
                + cov.loc[pname, pname]
                + 2 * cov.loc["Intercept", pname]
            )
            se = float(np.sqrt(max(var, 0)))
            lo, hi = mu - 1.96 * se, mu + 1.96 * se
        else:
            mu, lo, hi, se = np.nan, np.nan, np.nan, np.nan
        rows.append({"group": g, "mean": mu, "lo": lo, "hi": hi, "se": se})
    return pd.DataFrame(rows)


# ======================
# 5) 按年龄段 ACM
# ======================

def split_age_band(df_all):
    age2018 = df_all[df_all[WAVE_COL] == 4][[ID_COL, "age"]].dropna()

    def band(a):
        if a < 45:
            return np.nan
        if 45 <= a < 55:
            return "45–54"
        if 55 <= a < 65:
            return "55–64"
        return "≥65"

    age2018["age_band"] = age2018["age"].apply(band)
    return dict(zip(age2018[ID_COL], age2018["age_band"]))


def acm_by_ageband(df_w):
    id2band = split_age_band(df_w)
    df_w["age_band"] = df_w[ID_COL].map(id2band)
    df_w = df_w[df_w["age_band"].isin(["45–54", "55–64", "≥65"])].copy()

    out = []
    for band in ["45–54", "55–64", "≥65"]:
        sub = df_w[(df_w["age_band"] == band) & (df_w["is_w5"] == 1)].copy()
        if sub.empty or len(sub[ID_COL].unique()) < 5:
            print(f"Skipping age band {band}: insufficient data.")
            continue
        try:
            res = GEE.from_formula(
                f"{OUTCOME} ~ C(interaction_group)",
                groups=ID_COL, data=sub,
                family=Gaussian(), cov_struct=Exchangeable(),
                weights=sub["final_weight"]
            ).fit()
            mm = extract_absolute_means(res)
            mm["age_band"] = band
            out.append(mm)
        except Exception as e:
            print(f"Failed to fit GEE for age band {band}: {e}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["group", "mean", "lo", "hi", "se", "age_band"]
    )


# ======================
# 6) 复合主结果图 (点图 + 热图)
# ======================

def add_right_labelbar(ax, text, size="18%", pad=0.0,
                       text_kwargs=None, frame=True, inset=0.015,
                       draw_left_line=False):
    divider = make_axes_locatable(ax)
    ax_lbl = divider.append_axes("right", size=size, pad=pad)
    ax_lbl.set_xlim(0, 1)
    ax_lbl.set_ylim(0, 1)
    ax_lbl.set_xticks([])
    ax_lbl.set_yticks([])
    for sp in ax_lbl.spines.values():
        sp.set_visible(False)

    if text_kwargs is None:
        text_kwargs = {}
    ax_lbl.text(0.08, 0.5, text, ha="left", va="center",
                fontsize=12, fontweight="bold", **text_kwargs)

    if draw_left_line:
        ax_lbl.axvline(0, color="black", lw=1.2, zorder=5)

    if frame:
        rect = Rectangle((inset, inset),
                         1 - 2 * inset, 1 - 2 * inset,
                         transform=ax_lbl.transAxes,
                         fill=False, edgecolor="black",
                         linewidth=1.2, zorder=10)
        ax_lbl.add_patch(rect)
    return ax_lbl


def _plot_dotplot(ax, dfm, title, xlims,
                  show_yticklabels=True,
                  band=None, xmax_fixed=0.5,
                  label_text=None):
    sub = dfm.set_index("group").reindex(GROUPS).reset_index()
    y = np.arange(len(GROUPS))[::-1]

    if band is not None:
        if np.isfinite(band.get("lwr_wide", np.nan)) and np.isfinite(band.get("upr_wide", np.nan)):
            ax.axvspan(band["lwr_wide"], band["upr_wide"], alpha=0.25, zorder=0)
        if np.isfinite(band.get("lwr_narrow", np.nan)) and np.isfinite(band.get("upr_narrow", np.nan)):
            ax.axvspan(band["lwr_narrow"], band["upr_narrow"], alpha=0.40, zorder=0)

    x0 = 0.0 if band is None else band.get("null", 0.0)
    ax.axvline(x0, ls="--", c="gray", lw=1, zorder=1)
    ax.scatter(sub["mean"], y, s=45, color="black", zorder=2)

    ax.set_xlim(xlims[0], xmax_fixed)
    ax.axvline(xmax_fixed, color="black", lw=1.2, zorder=3)

    if "right" in ax.spines:
        ax.spines["right"].set_visible(False)

    ax.set_yticks(y)
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel("Absolute Causal Mean (z-score)")
    if show_yticklabels:
        ax.set_yticklabels(GROUP_LABELS_FRIENDLY)
    else:
        ax.set_yticklabels([])


def _plot_heatmap(ax, dfm, title, vlims):
    grid_mean = np.full((2, 2), np.nan)
    grid_annot = np.full((2, 2), "N/A", dtype=object)

    group_map = {
        "low_activate_low_passive": (0, 0),
        "low_activate_high_passive": (0, 1),
        "high_activate_low_passive": (1, 0),
        "high_activate_high_passive": (1, 1)
    }

    for _, r in dfm.iterrows():
        if r["group"] not in group_map:
            continue
        i, j = group_map[r["group"]]
        if pd.isna(r["mean"]):
            continue

        grid_mean[i, j] = r["mean"]
        is_sig = (r["lo"] > 0) or (r["hi"] < 0)
        annot_str = f"{r['mean']:.2f}" + ("*" if is_sig else "")
        grid_annot[i, j] = annot_str

    sns.heatmap(grid_mean, cmap="vlag", center=0,
                vmin=vlims[0], vmax=vlims[1],
                annot=grid_annot, fmt="",
                linewidths=1, linecolor='white',
                cbar=False,
                annot_kws={"size": 11},
                ax=ax)

    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xticklabels(["Low PSU", "High PSU"])
    ax.set_yticklabels(["Low ASU", "High ASU"])
    ax.set_xlabel("Passive Screen Usage (PSU)")
    ax.set_ylabel("Active Screen Usage (ASU)")


def compute_group_uncertainty_bands(acm_all, acm_band):
    """
    为每个年龄段生成两层不确定性带：
      - wide: 该年龄段4组CI整体[min(lo), max(hi)]
      - narrow: 4组均值的逆方差加权均值 ± 1.96*se(mean)
    """
    def make_row(age_name, df):
        df = df.copy().dropna(subset=["mean"])
        if df.empty:
            return {"age": age_name, "lwr_wide": np.nan, "upr_wide": np.nan,
                    "lwr_narrow": np.nan, "upr_narrow": np.nan, "null": 0.0}
        lwr_wide = float(np.nanmin(df["lo"].values))
        upr_wide = float(np.nanmax(df["hi"].values))
        if "se" in df.columns and np.isfinite(df["se"]).any():
            w = 1.0 / (np.clip(df["se"].values, 1e-12, None) ** 2)
            mu = float(np.average(df["mean"].values, weights=w))
            se_mu = float(np.sqrt(1.0 / np.sum(w)))
        else:
            mu = float(df["mean"].mean())
            se_mu = float(df["mean"].std(ddof=1) / np.sqrt(len(df)))
        lwr_narrow, upr_narrow = mu - 1.96 * se_mu, mu + 1.96 * se_mu
        return {"age": age_name,
                "lwr_wide": lwr_wide, "upr_wide": upr_wide,
                "lwr_narrow": lwr_narrow, "upr_narrow": upr_narrow,
                "null": 0.0}

    rows = [make_row("Overall", acm_all)]
    for b in ["45–54", "55–64", "≥65"]:
        rows.append(make_row(f"Age {b}",
                             acm_band[acm_band["age_band"] == b]))
    return pd.DataFrame(rows)


def plot_main_combined_figure(acm_all, acm_band, fname):
    print(f"Generating combined main results figure: {fname}...")

    bands = ["45–54", "55–64", "≥65"]
    titles = ["Overall", "Age 45–54", "Age 55–64", "Age ≥65"]
    all_data = [acm_all] + [acm_band[acm_band["age_band"] == b] for b in bands]

    band_df = compute_group_uncertainty_bands(acm_all, acm_band)
    band_map = {row["age"]: row for _, row in band_df.iterrows()}

    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.3)

    all_means = pd.concat([acm_all, acm_band], ignore_index=True)
    min_lo = float(np.nanmin(all_means["lo"].values))
    dot_left = min_lo - 0.1
    v_abs = float(np.nanmax(np.abs(all_means["mean"].values)))
    heatmap_vlims = (-v_abs - 0.05, v_abs + 0.05)

    dot_axes, heat_axes = [], []

    for i, (title, data) in enumerate(zip(titles, all_data)):
        ax_dot = fig.add_subplot(gs[0, i])
        _plot_dotplot(
            ax_dot, data, title,
            xlims=(dot_left, 0.5),
            show_yticklabels=(i == 0),
            band=band_map.get(title),
            xmax_fixed=0.5,
            label_text=None
        )
        dot_axes.append(ax_dot)

        add_right_labelbar(
            ax_dot,
            text=title,
            size="60%",
            pad=0.0,
            inset=0,
            draw_left_line=False
        )

        ax_heat = fig.add_subplot(gs[1, i])
        _plot_heatmap(ax_heat, data, title, heatmap_vlims)
        heat_axes.append(ax_heat)

    plt.setp([ax.get_yticklabels() for ax in dot_axes[1:]], visible=False)

    panel_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    for ax, lab in zip(dot_axes + heat_axes, panel_labels):
        ax.text(-0.18 if lab in ['A', 'E'] else -0.08,
                1.12, lab,
                transform=ax.transAxes,
                fontsize=16, fontweight='bold',
                va='top')

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.3])
    smap = plt.cm.ScalarMappable(
        cmap="vlag",
        norm=plt.Normalize(vmin=heatmap_vlims[0], vmax=heatmap_vlims[1])
    )
    smap.set_array([])
    fig.colorbar(smap, cax=cbar_ax, label="ACM (z-score)")

    fig.suptitle(
        "Absolute Causal Means (ACM) of Screen Time on Cognition (Wave 5)",
        fontsize=18, fontweight='bold', y=0.98
    )
    plt.tight_layout(rect=[0.02, 0.02, 0.90, 0.93])
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined main results: {fname}")


# ======================
# 7) 诊断图：权重 & Love Plot
# ======================

def plot_diagnostic_weights(df_w, fname):
    print(f"Generating combined weight diagnostics: {fname}...")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    bands = ["45–54", "55–64", "≥65"]
    sub_w5 = df_w[df_w["is_w5"] == 1].copy()

    w_all = sub_w5["final_weight"].dropna()
    sns.histplot(w_all, bins=40, ax=axes[0], kde=True)
    axes[0].set_title("Overall (Wave 5)")
    axes[0].set_xlabel("Final Weight")
    axes[0].set_ylabel("Count")

    for i, band in enumerate(bands):
        w_band = sub_w5[sub_w5["age_band"] == band]["final_weight"].dropna()
        if not w_band.empty:
            sns.histplot(w_band, bins=30, ax=axes[i + 1], kde=True)
        axes[i + 1].set_title(f"Age Band: {band}")
        axes[i + 1].set_xlabel("Final Weight")

    fig.suptitle(
        "Distribution of Stabilized Weights (IPTW x IPCW) at Wave 5",
        fontsize=16, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined weight diagnostics: {fname}")


def weight_summary_and_ess_print(df_w, by="age_band"):
    def ess(w):
        w = np.asarray(w, float)
        return (w.sum() ** 2) / (np.sum(w ** 2) + 1e-12)

    sub = df_w[df_w["is_w5"] == 1].copy()
    print("\n[权重摘要 @ wave5]")

    w_all = sub["final_weight"].dropna().values
    if len(w_all) > 0:
        print(f" Overall: n={len(w_all)}, ESS≈{ess(w_all):.1f}, "
              f"mean={np.mean(w_all):.3f}, sd={np.std(w_all):.3f}, "
              f"p1={np.percentile(w_all, 1):.3f}, "
              f"p50={np.percentile(w_all, 50):.3f}, "
              f"p99={np.percentile(w_all, 99):.3f}")

    for grp, d in sub.groupby(by, dropna=False):
        w = d["final_weight"].dropna().values
        if len(w) == 0:
            continue
        print(f" {by}={grp}: n={len(d)}, ESS≈{ess(w):.1f}, "
              f"mean={np.mean(w):.3f}, sd={np.std(w):.3f}, "
              f"p1={np.percentile(w, 1):.3f}, "
              f"p50={np.percentile(w, 50):.3f}, "
              f"p99={np.percentile(w, 99):.3f}")


def smd_weighted(x, t, w):
    x1, w1 = x[t == 1], w[t == 1]
    x0, w0 = x[t == 0], w[t == 0]
    m1 = np.average(x1, weights=w1)
    m0 = np.average(x0, weights=w0)
    v1 = np.average((x1 - m1) ** 2, weights=w1)
    v0 = np.average((x0 - m0) ** 2, weights=w0)
    sd = np.sqrt(0.5 * (v1 + v0) + 1e-12)
    return float((m1 - m0) / sd)


def add_high_flags(df):
    df = df.copy()
    df["HighAST"] = df["interaction_group"].isin(
        ["high_activate_low_passive", "high_activate_high_passive"]).astype(int)
    df["HighPST"] = df["interaction_group"].isin(
        ["low_activate_high_passive", "high_activate_high_passive"]).astype(int)
    return df


def plot_diagnostic_loveplots(df_w, covs, fname):
    print(f"Generating combined Love plots: {fname}...")

    sub = df_w[(df_w["is_w5"] == 1)].pipe(add_high_flags)
    bands = ["45–54", "55–64", "≥65"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True)

    for ax, band in zip(axes, bands):
        d = sub[sub["age_band"] == band].copy()
        if d.empty:
            ax.set_title(f"Age Band: {band}\n(No data)")
            continue

        rows = []
        for c in covs:
            if c not in d.columns or d[c].nunique() < 2:
                continue
            smd_unw = smd_weighted(d[c].values, d["HighPST"].values,
                                   np.ones(len(d)))
            smd_w = smd_weighted(d[c].values, d["HighPST"].values,
                                 d["final_weight"].values)
            rows.append((c, smd_unw, "Unweighted"))
            rows.append((c, smd_w, "Weighted"))

        if not rows:
            ax.set_title(f"Age Band: {band}\n(No valid covariates)")
            continue

        dd = pd.DataFrame(rows, columns=["Covariate", "SMD", "Type"])
        order = (dd[dd['Type'] == 'Unweighted']
                 .set_index('Covariate')['SMD']
                 .abs().sort_values(ascending=False).index)

        sns.stripplot(
            data=dd, y="Covariate", x="SMD", hue="Type",
            palette={"Unweighted": "gray", "Weighted": "blue"},
            order=order, jitter=False, dodge=True,
            marker="o", s=6, ax=ax
        )

        ax.axvline(0, color="black", ls="--", lw=1)
        ax.axvline(0.1, color="red", ls=":", lw=1)
        ax.axvline(-0.1, color="red", ls=":", lw=1)
        ax.set_title(f"Age Band: {band}")
        ax.set_xlabel("Standardized Mean Difference")
        ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,
               loc='upper center', bbox_to_anchor=(0.5, 0.02),
               ncol=2, title="Weighting Status")

    fig.suptitle(
        "Covariate Balance (Love Plot) for HighPSU vs LowPSU "
        "(within HighASU stratum)",
        fontsize=16, fontweight='bold', y=1.03
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined Love plots: {fname}")


# ======================
# 8) 其它诊断：正性、三重交互
# ======================

def positivity_quickcheck(df_w):
    d = df_w[(df_w["is_w5"] == 1)].pipe(add_high_flags)
    print("\n[Positivity quickcheck: P(HighPSU | HighASU=1, age_band) @ weighted]")
    for band, g in d.groupby("age_band", dropna=False):
        gg = g[g["HighAST"] == 1]
        if gg.empty:
            continue
        p = np.average(gg["HighPST"], weights=gg["final_weight"])
        print(f" age_band={band}: P≈{p:.2f}")


def test_three_way_interaction(df_w):
    sub = df_w[df_w["is_w5"] == 1].copy()
    sub["HighAST"] = sub["interaction_group"].isin(
        ["high_activate_low_passive", "high_activate_high_passive"]).astype(int)
    sub["HighPST"] = sub["interaction_group"].isin(
        ["low_activate_high_passive", "high_activate_high_passive"]).astype(int)
    sub["AgeBand"] = pd.Categorical(
        sub["age_band"],
        categories=["45–54", "55–64", "≥65"],
        ordered=True
    )

    if sub['AgeBand'].nunique() < 3:
        print("\n[Skipping Three-way interaction]: Not all age bands present in wave 5 data.")
        return

    formula = ("new29_z ~ HighAST + HighPST + HighAST:HighPST + "
               "C(AgeBand) + HighAST:C(AgeBand) + "
               "HighPST:C(AgeBand) + HighAST:HighPST:C(AgeBand)")

    try:
        res = GEE.from_formula(
            formula, groups=ID_COL, data=sub,
            family=Gaussian(), cov_struct=Exchangeable(),
            weights=sub["final_weight"]
        ).fit()
        print("\n[Three-way interaction model]\n", res.summary())
    except Exception as e:
        print(f"\n[Failed to fit Three-way interaction model]: {e}")


# ======================
# 9) MSM 内部稳健性：权重截断 / 协变量集 / IPCW
# ======================

def run_msm_sensitivity_scenarios(df_all):
    """
    在 MSM 框架内做稳健性分析：
      - 不同权重截断
      - 不同协变量集
      - IPCW 开/关
    结果写入 ACM_sensitivity_MSM.csv
    """
    scenarios = [
        {"name": "Main_1_99",
         "trunc_lo": 0.01, "trunc_hi": 0.99,
         "use_ipcw": True, "covset": "main"},
        {"name": "Trunc_2_5_97_5",
         "trunc_lo": 0.025, "trunc_hi": 0.975,
         "use_ipcw": True, "covset": "main"},
        {"name": "Trunc_5_95",
         "trunc_lo": 0.05, "trunc_hi": 0.95,
         "use_ipcw": True, "covset": "main"},
        {"name": "No_IPCW",
         "trunc_lo": 0.01, "trunc_hi": 0.99,
         "use_ipcw": False, "covset": "main"},
        {"name": "BaselineOnly_1_99",
         "trunc_lo": 0.01, "trunc_hi": 0.99,
         "use_ipcw": True, "covset": "baseline_only"},
    ]

    rows = []
    for sc in scenarios:
        print(f"\n[MSM sensitivity] running scenario: {sc['name']}")
        df_w_sc = construct_weights(
            df_all,
            trunc_lo=sc["trunc_lo"],
            trunc_hi=sc["trunc_hi"],
            use_ipcw=sc["use_ipcw"],
            covset=sc["covset"]
        )
        res_sc, _ = fit_gee_wave5(df_w_sc)
        acm_all_sc = extract_absolute_means(res_sc)
        acm_all_sc["age_band"] = "Overall"
        acm_all_sc["scenario"] = sc["name"]
        rows.append(acm_all_sc)

        acm_band_sc = acm_by_ageband(df_w_sc)
        if not acm_band_sc.empty:
            acm_band_sc["scenario"] = sc["name"]
            rows.append(acm_band_sc)

    acm_sens = pd.concat(rows, ignore_index=True)
    acm_sens.to_csv(OUT_MSM_SENS,
                    index=False, encoding="utf-8-sig")
    print(f"\n[MSM sensitivity] 已保存 {OUT_MSM_SENS}")
    return acm_sens


# ======================
# 10) PSM（倾向评分匹配）
# ======================

def run_psm_for_exposure(df_all,
                         exposure="AST",
                         cut_value=4,
                         base_wave=4):
    """
    exposure: "AST" 或 "PST"
    cut_value: >= cut_value 判为高暴露
    base_wave: 用哪一波作为 baseline 暴露 + 协变量
    返回匹配后的数据框（包含 T, new29_wave5, match_weight）
    """
    if exposure not in df_all.columns:
        raise ValueError(f"Exposure {exposure} not found in data.")

    dfb = df_all[df_all[WAVE_COL] == base_wave].copy()
    dfb = dfb.dropna(subset=[exposure])

    dfb["T"] = (dfb[exposure] >= cut_value).astype(int)

    df5 = df_all[df_all[WAVE_COL] == 5][[ID_COL, "new29"]].rename(
        columns={"new29": "new29_wave5"}
    )
    dfb = dfb.merge(df5, on=ID_COL, how="left")
    dfb = dfb.dropna(subset=["new29_wave5"])

    covs = [c for c in BASELINE_COVS if c in dfb.columns]
    X = dfb[covs].copy()
    for c in X.select_dtypes(include=["object"]).columns:
        X[c] = pd.Categorical(X[c]).codes

    T = dfb["T"].values

    lr = LogisticRegression(max_iter=500)
    lr.fit(X, T)
    ps = lr.predict_proba(X)[:, 1]
    dfb["ps"] = ps

    treated_idx = dfb.index[dfb["T"] == 1].tolist()
    control_idx = dfb.index[dfb["T"] == 0].tolist()

    X_t = ps[dfb["T"] == 1].reshape(-1, 1)
    X_c = ps[dfb["T"] == 0].reshape(-1, 1)

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(X_c)
    dist, idx_c_in_c = nn.kneighbors(X_t, return_distance=True)

    matched_pairs = []
    used_controls = set()
    for i_t, i_c_loc in zip(treated_idx, idx_c_in_c.flatten()):
        i_c = control_idx[i_c_loc]
        if i_c in used_controls:
            continue
        used_controls.add(i_c)
        matched_pairs.append((i_t, i_c))

    print(f"[PSM-{exposure}] 匹配到 {len(matched_pairs)} 对样本")

    idx_keep = [i for pair in matched_pairs for i in pair]
    df_match = dfb.loc[idx_keep].copy()
    df_match["match_weight"] = 1.0

    return df_match, len(matched_pairs)


def estimate_effect_psm(df_match):
    """
    在匹配样本上，用 WLS 回归估计 T 的效应
    """
    model = smf.wls("new29_wave5 ~ T",
                    data=df_match,
                    weights=df_match["match_weight"])
    res = model.fit()
    print(res.summary())
    beta = res.params["T"]
    se = res.bse["T"]
    ci_lo, ci_hi = beta - 1.96 * se, beta + 1.96 * se
    print(f"PSM 效应估计: {beta:.3f} (95% CI {ci_lo:.3f}, {ci_hi:.3f})")
    return beta, ci_lo, ci_hi


# ======================
# 11) E-value（未控制混杂敏感性）
# ======================

def run_weighted_logistic_for_evalue(df_w, cut_z=-1.0):
    """
    在加权样本上，把 new29_z 二值化为“认知受损”，
    估计 HighAST vs LowAST 的 OR（控制 HighPST）
    """
    sub = df_w[df_w["is_w5"] == 1].copy()
    sub = add_high_flags(sub)

    sub["impair"] = (sub[OUTCOME] <= cut_z).astype(int)

    X = sm.add_constant(sub[["HighAST", "HighPST"]])
    logit_model = sm.Logit(sub["impair"], X, freq_weights=sub["final_weight"])
    res = logit_model.fit(disp=False)
    print("\n[E-value logistic model]\n", res.summary())

    beta = res.params["HighAST"]
    se = res.bse["HighAST"]
    or_hat = np.exp(beta)
    ci_lo = np.exp(beta - 1.96 * se)
    ci_hi = np.exp(beta + 1.96 * se)
    print(f"OR(HighASU vs LowASU) = {or_hat:.3f} (95% CI {ci_lo:.3f}, {ci_hi:.3f})")
    return or_hat, ci_lo, ci_hi


def e_value(rr):
    """
    VanderWeele & Ding 的 E-value 定义
    rr: OR 或 RR
    """
    if rr < 1:
        rr = 1.0 / rr
    return rr + np.sqrt(rr * (rr - 1.0))


def compute_evalues_main(or_hat, ci_lo):
    e_point = e_value(or_hat)
    e_ci = e_value(ci_lo) if ci_lo > 1 else 1.0
    print(f"E-value (point estimate) = {e_point:.2f}")
    print(f"E-value (CI lower bound) = {e_ci:.2f}")
    return e_point, e_ci


# ======================
# 12) 负对照结局 & 反向因果
# ======================

def run_negative_control_outcome(df_all, nc_outcome_col):
    """
    负对照结局分析：nc_outcome_col 为负对照变量名
    思路：
      - 权重构造仍用主设定（MSM）
      - wave5 上用 nc_outcome_col 作为结局，拟合 GEE
      - 看四组 ACM 是否接近 0 且 CI 跨 0
    """
    df_w_nc = construct_weights(df_all)  # 主设定
    sub = df_w_nc[df_w_nc["is_w5"] == 1].copy()

    if nc_outcome_col not in sub.columns:
        raise ValueError(f"负对照变量 {nc_outcome_col} 不在数据中")

    sub = sub.dropna(subset=[nc_outcome_col]).copy()

    # 标准化到 z 分
    sub["nc_z"] = (sub[nc_outcome_col] - sub[nc_outcome_col].mean()) / \
                  sub[nc_outcome_col].std(ddof=0)

    model = GEE.from_formula(
        "nc_z ~ C(interaction_group)",
        groups=ID_COL, data=sub,
        family=Gaussian(), cov_struct=Exchangeable(),
        weights=sub["final_weight"]
    )
    res = model.fit()
    print("\n[Negative control outcome GEE]\n", res.summary())
    nc_acm = extract_absolute_means(res)
    print("\nNegative control ACM:\n", nc_acm)

    out_nc = OUTPUT_DIR / f"{OUT_NEGCONTROL_PREFIX}{nc_outcome_col}.csv"
    nc_acm.to_csv(out_nc, index=False, encoding="utf-8-sig")
    print(f"[Negative control] 已保存负对照 ACM 结果到: {out_nc}")
    nc_acm["outcome"] = nc_outcome_col
    return nc_acm


def restrict_to_cognitively_intact(df_all,
                                   base_wave=4,
                                   cut_z=-1.0):
    """
    以 base_wave 的 new29_z 作为基线认知，
    剔除当时已低于 cut_z 的个体
    """
    df_tmp = df_all.copy()
    df_tmp = to_z_by_wave(df_tmp, score_col="new29",
                          wave_col=WAVE_COL, out_col=OUTCOME)
    base = df_tmp[df_tmp[WAVE_COL] == base_wave][[ID_COL, OUTCOME]].rename(
        columns={OUTCOME: "baseline_cog_z"}
    )
    df_tmp = df_tmp.merge(base, on=ID_COL, how="left")
    df_tmp["baseline_impair"] = (df_tmp["baseline_cog_z"] <= cut_z).astype(int)
    keep_ids = df_tmp[df_tmp["baseline_impair"] == 0][ID_COL].unique()
    df_restricted = df_all[df_all[ID_COL].isin(keep_ids)].copy()
    print(f"剔除基线认知受损个体后，剩余样本 ID 数: {len(keep_ids)}")
    return df_restricted


def run_reverse_causality_check(df_all):
    """
    剔除基线认知受损个体后，重新跑 MSM + GEE 的 ACM
    """
    df_restricted = restrict_to_cognitively_intact(df_all,
                                                  base_wave=4,
                                                  cut_z=-1.0)
    df_w_res = construct_weights(df_restricted)
    res_res, _ = fit_gee_wave5(df_w_res)
    acm_res = extract_absolute_means(res_res)
    print("\n[Reverse causality check] ACM (restricted sample):\n", acm_res)

    acm_res.to_csv(OUT_REVERSE_CAUSAL,
                   index=False, encoding="utf-8-sig")
    print(f"[Reverse causality] 已保存 ACM 结果到: {OUT_REVERSE_CAUSAL}")
    acm_res["restricted"] = True
    return acm_res


# ======================
# 13) 主流程
# ======================

def main():
    # 读数据
    df_all = read_and_rename(DATA_FILE)

    # ---- 主 MSM 权重 & GEE ----
    df_w_main = construct_weights(df_all,
                                  trunc_lo=0.01,
                                  trunc_hi=0.99,
                                  use_ipcw=True,
                                  covset="main")

    # 总体 ACM
    res_main, sub_main = fit_gee_wave5(df_w_main)
    coef_table = summarize_main_coeffs(res_main)
    try:
        coef_table.to_excel(OUT_COEF_XLSX, index=False)
        print(f"Saved main coefficient table Excel: {OUT_COEF_XLSX}")
    except Exception as exc:
        print(f"Failed to write Excel coefficients file: {exc}")

    acm_all = extract_absolute_means(res_main)
    acm_all.to_csv(OUT_MEAN_CSV_ALL,
                   index=False, encoding="utf-8-sig")
    print("总体 ACM：\n", acm_all)

    # 分年龄 ACM
    acm_band = acm_by_ageband(df_w_main)
    acm_band.to_csv(OUT_MEAN_CSV_BAND,
                    index=False, encoding="utf-8-sig")
    print("\n分年龄 ACM（前5行）：\n", acm_band.head())

    # 主结果图（森林 + 热图）
    if not acm_all.empty and not acm_band.empty:
        plot_main_combined_figure(acm_all, acm_band, FIG_MAIN_RESULTS)
    else:
        print("Warning: Skipping main results plot due to empty data.")

    # 诊断图
    # 把 age_band merge 进 df_w_main 以便画权重图 & Love plot
    id2band = split_age_band(df_all)
    df_w_main["age_band"] = df_w_main[ID_COL].map(id2band)

    weight_summary_and_ess_print(df_w_main, by="age_band")
    plot_diagnostic_weights(df_w_main, FIG_DIAG_WEIGHTS)

    covs = ["age", "raeducl", "hrural", "income_total",
            "chronicnum", "total_cognition",
            "cesd", "drink_score", "smoke_score",
            "sleep_score", "pa_weekly", "social"]
    plot_diagnostic_loveplots(df_w_main, covs, FIG_DIAG_LOVE)

    positivity_quickcheck(df_w_main)
    test_three_way_interaction(df_w_main)

    # ---- MSM 内部稳健性（权重截断 / 协变量集 / IPCW） ----
    acm_sens = run_msm_sensitivity_scenarios(df_all)

    print("\n--- 主分析 + MSM 内部稳健性分析已完成 ---")

    # ================== 四类稳健性分析 ==================

    # 存放所有稳健性结果的汇总（便于生成一张表）
    robust_rows = []

    # 1) PSM：AST & PST 各做一遍
    try:
        # AST：cut_value=4（>=4 视为高 AST）
        df_match_ast, n_pair_ast = run_psm_for_exposure(df_all,
                                                        exposure="AST",
                                                        cut_value=4)
        ast_beta, ast_lo, ast_hi = estimate_effect_psm(df_match_ast)
        robust_rows.append({
            "analysis_type": "PSM",
            "target": "ASU_high_vs_low",
            "estimate": ast_beta,
            "ci_lo": ast_lo,
            "ci_hi": ast_hi,
            "extra_info": f"n_pairs={n_pair_ast}"
        })

        # PST：cut_value=2（>=2 视为高 PST）
        df_match_pst, n_pair_pst = run_psm_for_exposure(df_all,
                                                        exposure="PST",
                                                        cut_value=2)
        pst_beta, pst_lo, pst_hi = estimate_effect_psm(df_match_pst)
        robust_rows.append({
            "analysis_type": "PSM",
            "target": "PSU_high_vs_low",
            "estimate": pst_beta,
            "ci_lo": pst_lo,
            "ci_hi": pst_hi,
            "extra_info": f"n_pairs={n_pair_pst}"
        })

        # 单独保存一个 PSM 总结表
        psm_df = pd.DataFrame([r for r in robust_rows if r["analysis_type"] == "PSM"])
        psm_df.to_csv(OUT_PSM_SUMMARY, index=False, encoding="utf-8-sig")
        print(f"[PSM] 已保存 {OUT_PSM_SUMMARY}")
    except Exception as e:
        print(f"[PSM] 运行失败：{e}")

    # 2) E-value：基于主 MSM 权重的加权 logistic
    try:
        or_hat, or_lo, or_hi = run_weighted_logistic_for_evalue(df_w_main,
                                                                cut_z=-1.0)
        e_point, e_ci = compute_evalues_main(or_hat, or_lo)
        robust_rows.append({
            "analysis_type": "Evalue",
            "target": "HighASU_vs_LowASU",
            "estimate": or_hat,
            "ci_lo": or_lo,
            "ci_hi": or_hi,
            "extra_info": f"E_point={e_point:.2f};E_CI={e_ci:.2f}"
        })
        e_df = pd.DataFrame([r for r in robust_rows if r["analysis_type"] == "Evalue"])
        e_df.to_csv(OUT_EVALUE_SUMMARY, index=False, encoding="utf-8-sig")
        print(f"[E-value] 已保存 {OUT_EVALUE_SUMMARY}")
    except Exception as e:
        print(f"[E-value] 运行失败：{e}")

    # 3) 负对照结局分析：用 chronicnum（慢性病数量）作为负对照结局
    try:
        nc_acm = run_negative_control_outcome(df_all,
                                              nc_outcome_col=NEGATIVE_CONTROL_VAR)
        # 将每个组作为单独条目加入汇总
        for _, row in nc_acm.iterrows():
            robust_rows.append({
                "analysis_type": "NegativeControl",
                "target": f"group={row['group']}",
                "estimate": row["mean"],
                "ci_lo": row["lo"],
                "ci_hi": row["hi"],
                "extra_info": f"outcome={NEGATIVE_CONTROL_VAR}"
            })
    except Exception as e:
        print(f"[Negative control] 运行失败：{e}")

    # 4) 反向因果分析：剔除基线认知受损个体后重跑 MSM
    try:
        acm_rc = run_reverse_causality_check(df_all)
        for _, row in acm_rc.iterrows():
            robust_rows.append({
                "analysis_type": "ReverseCausality",
                "target": f"group={row['group']}",
                "estimate": row["mean"],
                "ci_lo": row["lo"],
                "ci_hi": row["hi"],
                "extra_info": "baseline_impair_removed"
            })
    except Exception as e:
        print(f"[Reverse causality] 运行失败：{e}")

    # ==== 汇总四类稳健性分析成一张表 ====
    if robust_rows:
        robust_df = pd.DataFrame(robust_rows)
        robust_df.to_csv(OUT_ROBUST_SUMMARY,
                         index=False, encoding="utf-8-sig")
        print(f"[Robustness] 已汇总四类稳健性分析到: {OUT_ROBUST_SUMMARY}")
    else:
        print("[Robustness] 没有可汇总的稳健性结果")

    print("\n--- 主因果效应 + MSM 内部稳健性 + PSM + E-value + 负对照结局 + 反向因果分析 已全部完成 ---")


if __name__ == "__main__":
    main()
