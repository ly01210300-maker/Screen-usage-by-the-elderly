import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.utils import resample
from pathlib import Path

# ======================
# 0. 基础设置
# ======================
data_file = r"C:\Users\jinjh\Desktop\调研2\CHARLS\output_standardized(3)(1).xlsx"
OUT_XLSX = "mediation_Ew4_Mw5_Yw5_controlYw4.xlsx"
N_BOOT = 1000   # 正式跑建议>=2000
SEED = 42
np.random.seed(SEED)

# ======================
# 1. 读取数据 & 标准化列名
# ======================
df = pd.read_excel(data_file)
df.columns = (
    df.columns
      .astype(str)
      .str.strip()
      .str.replace(r"[（）()]", "", regex=True)         # 去括号
      .str.replace(r"[^0-9a-zA-Z_]", "_", regex=True)  # 非字母数字替换为下划线
)

# 必要列名检查
required_cols = ["ID", "wave", "new29", "AST", "PST",
                 "age", "ragender", "hrural", "raeducl", "hhcperc",
                 "house", "sisb", "cesd", "flonel", "activity_score",
                 "LI", "social", "sleep_score", "drink_score", "srh", "chronicnum"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"数据缺少必要列：{missing}")

# 限定样本：年龄>=45（按你的原始设定）
df = df[df["age"] >= 45].copy()

# ======================
# 2. 划分 wave4 / wave5 并对齐同一受试者
# ======================
w4 = df[df["wave"] == 4].copy()
w5 = df[df["wave"] == 5].copy()

# 按 ID 合并，生成 _w4 / _w5 后缀
# 注意：如果一个ID在某一波有多行，需要先行汇总或去重；这里假定每ID每波唯一
w4_cols = ["ID", "AST", "PST", "new29", "age", "ragender", "hrural", "raeducl", "hhcperc"]
w5_cols = ["ID", "new29", "house", "sisb", "cesd", "flonel", "activity_score",
           "LI", "social", "sleep_score", "drink_score", "srh", "chronicnum"]

w4_ren = {c: f"{c}_w4" for c in w4_cols if c != "ID"}
w5_ren = {c: f"{c}_w5" for c in w5_cols if c != "ID"}

d = (w4[w4_cols].rename(columns=w4_ren)
       .merge(w5[w5_cols].rename(columns=w5_ren), on="ID", how="inner"))

# ======================
# 3. 变量集合（根据你的要求固定）
# ======================
# 暴露（E）：wave4 的 AST/PST
exposures = ["AST_w4", "PST_w4"]

# 中介（M）：wave5 的中介
mediators = [
    "cesd_w5", "sisb_w5", "house_w5", "LI_w5", "social_w5",
    "sleep_score_w5", "drink_score_w5", "flonel_w5",
    "activity_score_w5", "srh_w5", "chronicnum_w5"
]

# 结局（Y）：wave5 的 new29，并控制 wave4 的 new29
Y = "new29_w5"
Y_base = "new29_w4"

# 协变量（C）：统一 wave4 的基线人口学/社经
C_w4_candidates = ["age_w4", "ragender_w4", "raeducl_w4", "hhcperc_w4", "hrural_w4"]
covariates = [c for c in C_w4_candidates if c in d.columns]  # 仅保留实际存在的列
if len(covariates) == 0:
    raise ValueError("wave4 基线协变量一个都没匹配到，请检查列名。")

# ======================
# 4. 工具函数（建公式 & 中介分析）
# ======================
def build_formula(lhs, rhs_list):
    rhs = [x for x in rhs_list if isinstance(x, str) and len(x.strip()) > 0]
    return f"{lhs} ~ " + " + ".join(rhs) if rhs else f"{lhs} ~ 1"

def causal_mediation_ancova(df_in, exposure, mediator, outcome, y_base, covariates,
                            n_bootstrap=1000, seed=42):
    """
    方案：E(w4) -> M(w5) -> Y(w5 | Y_w4, C_w4)
    中介式： M_w5 ~ E_w4 + C_w4
    结局式： Y_w5 ~ E_w4 + M_w5 + Y_w4 + C_w4
    效应分解：NIE = a*b, NDE = c', TE = NDE + NIE
    """
    seq = np.random.SeedSequence(seed, spawn_key=(abs(hash(exposure)) & 0xFFFFFFFF, abs(hash(mediator)) & 0xFFFFFFFF))
    rng = np.random.default_rng(seq)

    other_exposures = [e for e in exposures if e != exposure and e in df_in.columns]

    # 丢弃缺失（仅保留该曝光-中介-结局与所需协变量完整的行）
    needed = [exposure, mediator, outcome, y_base] + covariates + other_exposures
    df_run = df_in.dropna(subset=needed).copy()
    if df_run.empty:
        return None

    # 第一阶段：暴露 -> 中介
    fm_m = build_formula(mediator, [exposure] + other_exposures + covariates)
    mdl_m = smf.ols(fm_m, data=df_run).fit()

    # 第二阶段：暴露 + 中介 -> 结局（同时控制基线 Y）
    fm_y = build_formula(outcome, [exposure] + other_exposures + [mediator, y_base] + covariates)
    mdl_y = smf.ols(fm_y, data=df_run).fit()

    # 系数
    a = mdl_m.params.get(exposure, 0.0)
    b = mdl_y.params.get(mediator, 0.0)
    c_prime = mdl_y.params.get(exposure, 0.0)

    # 效应分解
    NIE = a * b
    NDE = c_prime
    TE = NDE + NIE
    proportion = NIE / TE if TE != 0 else np.nan

    # bootstrap
    boot = []
    n = len(df_run)
    for _ in range(n_bootstrap):
        random_state = int(rng.integers(0, np.iinfo(np.int32).max))
        d_b = resample(df_run, replace=True, n_samples=n, random_state=random_state)
        try:
            m_b = smf.ols(build_formula(mediator, [exposure] + other_exposures + covariates), data=d_b).fit()
            y_b = smf.ols(build_formula(outcome, [exposure] + other_exposures + [mediator, y_base] + covariates), data=d_b).fit()
            a_b = m_b.params.get(exposure, 0.0)
            b_b = y_b.params.get(mediator, 0.0)
            c_b = y_b.params.get(exposure, 0.0)
            NIE_b = a_b * b_b
            NDE_b = c_b
            TE_b = NDE_b + NIE_b
            prop_b = NIE_b / TE_b if TE_b != 0 else np.nan
            boot.append([NDE_b, NIE_b, TE_b, prop_b])
        except Exception:
            continue

    boot = np.array(boot)
    if boot.shape[0] == 0:
        NDE_ci = [np.nan, np.nan]
        NIE_ci = [np.nan, np.nan]
        TE_ci = [np.nan, np.nan]
        Prop_ci = [np.nan, np.nan]
    else:
        NDE_ci = np.percentile(boot[:, 0], [2.5, 97.5])
        NIE_ci = np.percentile(boot[:, 1], [2.5, 97.5])
        TE_ci  = np.percentile(boot[:, 2], [2.5, 97.5])
        valid_prop = boot[:, 3][~np.isnan(boot[:, 3])]
        Prop_ci = np.percentile(valid_prop, [2.5, 97.5]) if valid_prop.size > 0 else [np.nan, np.nan]

    return {
        "Exposure": exposure.replace("_w4",""),
        "Mediator": mediator.replace("_w5",""),
        "NDE": NDE, "NDE_CI": NDE_ci,
        "NIE": NIE, "NIE_CI": NIE_ci,
        "TE": TE,   "TE_CI": TE_ci,
        "Proportion_NIE_TE": proportion, "Prop_CI": Prop_ci
    }

# ======================
# 5. 逐一中介估计
# ======================
results = []
for E in exposures:
    for M in mediators:
        out = causal_mediation_ancova(
            df_in=d,
            exposure=E, mediator=M,
            outcome=Y, y_base=Y_base,
            covariates=covariates,
            n_bootstrap=N_BOOT, seed=SEED
        )
        if out is not None:
            results.append(out)

# ======================
# 6. 输出结果
# ======================
res_df = pd.DataFrame(results)
res_df.to_excel(OUT_XLSX, index=False)
print(f"完成 已保存: {OUT_XLSX}")
print(res_df.head(20))