# heterogeneity_2018to2020_weighted_fixed_v2.py
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats

# ==========================
# 0. 基础设置（保留你的风格）
# ==========================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.linewidth'] = 1.2
sns.set(style="whitegrid", font_scale=1.3)

RESULT_DIR = "heterogeneity_results_v2"
os.makedirs(RESULT_DIR, exist_ok=True)

# ==========================
# 1. 路径与波次设定（2018 暴露 → 2020 结局）
# ==========================
file_path = r"C:\Users\jinjh\Desktop\测试代码\output_standardized(3)(1).xlsx"
EXPOSURE_WAVE = 4     # 2018：AST/PST 与基线协变量
OUTCOME_WAVE  = 5     # 2020：认知结局

# ==========================
# 2. 读取数据 & 基本校验
# ==========================
df_all = pd.read_excel(file_path)

# 自动识别 ID 列
id_candidates = ["id","pid","ID","mergeid","charlsid","individual_id","idmerge","merge_id"]
id_col = next((c for c in id_candidates if c in df_all.columns), None)
if id_col is None:
    raise ValueError("[警告] 未找到个体ID列（候选：id/pid/mergeid/charlsid/...）。请在代码中手动设置 id_col。")

needed_cols = ['wave','AST','PST','total_cognitionnew','raeducl','flonel','hrural','ragender',
               'age','hhcperc','疾病总数_fillna0','srh','cesd']
miss_cols = [c for c in needed_cols if c not in df_all.columns]
if miss_cols:
    raise ValueError(f"[警告] 缺少必要列：{miss_cols}")

# ==========================
# 3. 构建 2018（暴露/基线） 与 2020（结局）数据
# ==========================
df18 = df_all[df_all["wave"] == EXPOSURE_WAVE].copy()
df20 = df_all[df_all["wave"] == OUTCOME_WAVE].copy()

# 关键变量重命名（2018 基线/暴露）
df18 = df18[[id_col, 'AST','PST','total_cognitionnew','raeducl','flonel','hrural','ragender',
             'age','hhcperc','疾病总数_fillna0','srh','cesd']].rename(columns={
    'AST': 'Active_ScreenTime',
    'PST': 'Passive_ScreenTime',
    'total_cognitionnew': 'cog_2018',
    'raeducl': 'raeducl18',
    'flonel': 'flonel18',
    'hrural': 'hrural18',
    'ragender': 'ragender18',
    'age': 'age18',
    'hhcperc': 'hhcperc18',
    '疾病总数_fillna0': 'disease18',
    'srh': 'srh18',
    'cesd': 'cesd18'
})

# 2020 结局
df20 = df20[[id_col, 'total_cognitionnew']].rename(columns={'total_cognitionnew': 'cog_2020'})

# 合并：保留 2018 有暴露的个体
df = df18.merge(df20, on=id_col, how='left')

# 仅保留暴露与结局均可用的样本用于主分析（WLS 会再做一次权重可用性检查）
df = df.dropna(subset=['Active_ScreenTime','Passive_ScreenTime','cog_2020']).copy()

print(f"2018(暴露)样本量：{len(df18)}；合并后且有2020结局的有效样本量：{len(df)}")

# 将暴露转为整数型（有序分类）
df['Active_ScreenTime']  = df['Active_ScreenTime'].astype(int)
df['Passive_ScreenTime'] = df['Passive_ScreenTime'].astype(int)

# ==========================
# 4. 分组变量重编码（沿用你的规则；基于2018协变量）
# ==========================
def classify_education(x):
    if x <= 1:   return "Low"
    elif x == 2: return "Medium"
    else:        return "High"

def classify_loneliness(x):
    if x == 1:   return "Very Low"
    elif x == 2: return "Low"
    elif x == 3: return "High"
    else:        return "Very High"

def classify_age(x):
    if 45 <= x <= 55:    return "45-55"
    elif 55 < x <= 65:   return "55-65"
    else:                return "65+"

def classify_hhcperc(x):
    if 0 <= x <= 10000:        return "0-10000"
    elif 10000 < x <= 20000:   return "10000-20000"
    else:                      return "20000+"

def classify_disease(x):
    if 0 <= x <= 2:    return "0-3"
    elif 3 <= x <= 5:  return "4-7"
    else:              return "8-11"

def classify_srh(x):
    if 1 <= x <= 2: return "Good"
    elif x == 3:   return "Fair"
    else:          return "Poor"

def classify_cesd(x):
    if 0 <= x <= 6:   return "0-10"
    elif 7 <= x <= 10:return "11-20"
    else:              return "21-30"

df["Education"]    = df["raeducl18"].apply(classify_education)
df["Loneliness"]   = df["flonel18"].apply(classify_loneliness)
df["UrbanRural"]   = df["hrural18"].apply(lambda x: "Urban" if x == 0 else "Rural")
df["Gender"]       = df["ragender18"].apply(lambda x: "Male" if x == 1 else "Female")
df["Age_Group"]    = df["age18"].apply(classify_age)
df["Income_Group"] = df["hhcperc18"].apply(classify_hhcperc)
df["Disease_Group"]= df["disease18"].apply(classify_disease)
df["SRH_Group"]    = df["srh18"].apply(classify_srh)
df["CESD_Group"]   = df["cesd18"].apply(classify_cesd)

# ==========================
# 5. 稳定化权重：IPTW（2018全体） + IPCW（2018→2020）
# ==========================
def _ordered_stab_ipw(exposure, X, name):
    """
    exposure: pd.Series (index=ID; int categories, e.g., 0-6 / 0-2)
    X: DataFrame (index=ID) of baseline covariates (2018, 含 cog_2018)
    return: stabilized weight Series (index=ID)
    """
    tmp = pd.concat([exposure.rename('y'), X], axis=1).dropna()
    y = tmp['y'].astype(int)
    X_mat = tmp[X.columns].copy()
    cats = np.sort(y.unique())

    try:
        # Ordered logit（有序多分类）
        mod = OrderedModel(y, X_mat, distr='logit')
        res = mod.fit(method='bfgs', disp=False)
        prob_cond = res.predict(X_mat).to_numpy()  # <- 关键修正：转为 ndarray 再索引
        where = np.searchsorted(cats, y.values)
        p_cond = prob_cond[np.arange(len(y)), where]
    except Exception as e:
        # 回退至多项logit
        print(f"[警告] {name} 的 OrderedModel 拟合失败，转用 MNLogit: {e}")
        y_cat = pd.Categorical(y, categories=cats, ordered=True)
        X_mn = sm.add_constant(X_mat, has_constant='add')
        mnlogit = sm.MNLogit(y_cat.codes, X_mn)
        mres = mnlogit.fit(method='newton', disp=False)
        prob_matrix = np.asarray(mres.predict(X_mn))
        where = y_cat.codes
        p_cond = prob_matrix[np.arange(len(y)), where]

    # 稳定化分子：边际概率 P(A=a)
    p_marg = y.value_counts(normalize=True).reindex(cats).values
    numer = p_marg[np.searchsorted(cats, y.values)]

    sw = pd.Series(numer / np.clip(p_cond, 1e-10, 1.0), index=tmp.index, name=f"sw_{name}")
    return sw.reindex(X.index)

def _logit_stab_ipcw(obs, X):
    """
    obs: Series(index=ID) 是否在2020被成功随访并有结局（1/0）
    X:   DataFrame(index=ID) 2018 基线协变量
    """
    tmp = pd.concat([obs.rename('obs'), X], axis=1).copy()
    tmp['obs'] = tmp['obs'].fillna(0).astype(int)
    Xfit = sm.add_constant(tmp[X.columns], has_constant='add')

    try:
        logit = sm.Logit(tmp['obs'], Xfit)
        res = logit.fit(disp=False)
        p_cond = pd.Series(res.predict(Xfit), index=tmp.index)
    except Exception as e:
        print(f"[警告] IPCW Logit 拟合出现问题：{e}，使用常数概率代替")
        p_cond = pd.Series(tmp['obs'].mean(), index=tmp.index)

    numer = tmp['obs'].mean()
    w = pd.Series(numer / np.clip(p_cond, 1e-10, 1.0), index=tmp.index, name="sw_ipcw")
    return w

# 处理模型协变量（2018）
treat_covars = ['age18','ragender18','hrural18','raeducl18','hhcperc18','disease18','srh18','cesd18','flonel18','cog_2018']
treat_covars = [c for c in treat_covars if c in df18.columns]

# ---- 用 2018 全体样本估 IPTW（按 ID 对齐）----
X_treat_18 = df18[[id_col] + treat_covars].copy().set_index(id_col)

# 缺失填补（数值=中位数；分类=众数）
for c in treat_covars:
    if pd.api.types.is_numeric_dtype(X_treat_18[c]):
        X_treat_18[c] = X_treat_18[c].fillna(X_treat_18[c].median())
    else:
        m = X_treat_18[c].mode()
        X_treat_18[c] = X_treat_18[c].fillna(m.iloc[0] if not m.empty else 0)

y_ast_18 = df18.set_index(id_col)['Active_ScreenTime']
y_pst_18 = df18.set_index(id_col)['Passive_ScreenTime']

sw_ast_18 = _ordered_stab_ipw(y_ast_18, X_treat_18, name="ast")
sw_pst_18 = _ordered_stab_ipw(y_pst_18, X_treat_18, name="pst")

# ---- IPCW：在 2018 全体上估 2020 观测概率（按 ID 对齐）----
df18_for_ipcw = df18[[id_col] + treat_covars].copy().set_index(id_col)
for c in treat_covars:
    if pd.api.types.is_numeric_dtype(df18_for_ipcw[c]):
        df18_for_ipcw[c] = df18_for_ipcw[c].fillna(df18_for_ipcw[c].median())
    else:
        m = df18_for_ipcw[c].mode()
        df18_for_ipcw[c] = df18_for_ipcw[c].fillna(m.iloc[0] if not m.empty else 0)

obs2020 = df20[[id_col]].assign(observed_2020=1).set_index(id_col)
df_ipcw = df18_for_ipcw.join(obs2020, how='left')
df_ipcw['observed_2020'] = df_ipcw['observed_2020'].fillna(0).astype(int)

ipcw_all = _logit_stab_ipcw(df_ipcw['observed_2020'], df_ipcw[treat_covars])  # Series(index=ID)

# ---- 组装最终权重，并按 ID 合并到 df ----
w_df = pd.DataFrame(index=X_treat_18.index)
w_df['sw_ast']  = sw_ast_18
w_df['sw_pst']  = sw_pst_18
w_df['sw_ipcw'] = ipcw_all
w_df['final_weight'] = (w_df['sw_ast'] * w_df['sw_pst'] * w_df['sw_ipcw']).astype(float)

# 截断(1%-99%) + 归一
q1, q99 = w_df['final_weight'].quantile([0.01, 0.99])
w_df['final_weight'] = w_df['final_weight'].clip(q1, q99)
w_df['final_weight'] = w_df['final_weight'] / w_df['final_weight'].mean()

# （可选）若你有 CHARLS 官方样本权重，可叠乘：例如 df18['weight_2018'] 列
# if 'weight_2018' in df18.columns:
#     w_df = w_df.join(df18.set_index(id_col)['weight_2018'])
#     w_df['final_weight'] = w_df['final_weight'] * w_df['weight_2018']
#     w_df['final_weight'] = w_df['final_weight'] / w_df['final_weight'].mean()

# 合并到主分析样本
df = df.merge(w_df[['final_weight']].reset_index(names=id_col), on=id_col, how='left')
df = df[df['final_weight'].notna()].copy()  # 确保 WLS 的权重可用

valid_w = df['final_weight']
ess = (valid_w.sum()**2) / np.sum(valid_w**2)
print(f"权重摘要：p1={valid_w.quantile(0.01):.3f}, p50={valid_w.quantile(0.50):.3f}, p99={valid_w.quantile(0.99):.3f}, ESS≈{ess:.0f}")

# ==========================
# 6. 交互模型 → 提取亚组边际效应（替代“分层分别回归”）
# ==========================
base_covars_all = {
    'Education':     ['age18','C(hrural18)','C(ragender18)','hhcperc18','disease18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'Loneliness':    ['age18','C(hrural18)','C(ragender18)','C(raeducl18)','hhcperc18','disease18','C(srh18)','C(cesd18)','cog_2018'],
    'UrbanRural':    ['age18','C(ragender18)','C(raeducl18)','hhcperc18','disease18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'Gender':        ['age18','C(hrural18)','C(raeducl18)','hhcperc18','disease18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'Age_Group':     ['C(hrural18)','C(ragender18)','C(raeducl18)','hhcperc18','disease18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'Income_Group':  ['age18','C(hrural18)','C(ragender18)','C(raeducl18)','disease18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'Disease_Group': ['age18','C(hrural18)','C(ragender18)','C(raeducl18)','hhcperc18','C(srh18)','C(cesd18)','flonel18','cog_2018'],
    'SRH_Group':     ['age18','C(hrural18)','C(ragender18)','C(raeducl18)','hhcperc18','disease18','C(cesd18)','flonel18','cog_2018'],
    'CESD_Group':    ['age18','C(hrural18)','C(ragender18)','C(raeducl18)','hhcperc18','disease18','C(srh18)','flonel18','cog_2018'],
}

order = ["Education", "Loneliness", "UrbanRural", "Gender",
         "Age_Group", "Income_Group", "Disease_Group", "SRH_Group", "CESD_Group"]

level_orders = {
    "Education":   ["Low", "Medium", "High"],
    "Loneliness":  ["Very Low", "Low", "High", "Very High"],
    "UrbanRural":  ["Urban", "Rural"],
    "Gender":      ["Male", "Female"],
    "Age_Group":   ["45-55", "55-65", "65+"],
    "Income_Group":["0-10000", "10000-20000", "20000+"],
    "Disease_Group":["0-3", "4-7", "8-11"],
    "SRH_Group":   ["Good", "Fair", "Poor"],
    "CESD_Group":  ["0-10", "11-20", "21-30"]
}

def _fit_interaction_and_extract(df_use, subgroup):
    """
    对给定的 subgroup（如 Education），拟合单一的“加权交互模型”，
    然后对每个水平提取 AST 与 PST 的边际效应（主效应+交互）。
    """
    levs = level_orders[subgroup]
    df_use = df_use[df_use[subgroup].isin(levs)].copy()
    df_use[subgroup] = pd.Categorical(df_use[subgroup], categories=levs, ordered=True)

    covars = [c for c in base_covars_all[subgroup]
              if c.startswith('C(') or (c in df_use.columns)]

    formula = (
        f"cog_2020 ~ Active_ScreenTime + Passive_ScreenTime + C({subgroup})"
        f" + Active_ScreenTime:C({subgroup}) + Passive_ScreenTime:C({subgroup})"
        f" + {' + '.join(covars)}"
    )

    cols_for_model = (
        ['cog_2020','Active_ScreenTime','Passive_ScreenTime',subgroup,'final_weight'] +
        [c.replace('C(','').replace(')','') if c.startswith('C(') else c for c in covars]
    )
    dfm = df_use.dropna(subset=[col for col in cols_for_model if col in df_use.columns]).copy()

    if len(dfm) < 100:
        print(f"[提示] {subgroup}: 有效样本较少 n={len(dfm)}，谨慎解读。")

    model = smf.wls(formula, data=dfm, weights=dfm['final_weight']).fit(cov_type="HC3")

    # 提取“主效应 + 交互”的边际效应
    def marginal_effect(exposure_var, level):
        pname = model.params.index.tolist()
        inter1 = f"{exposure_var}:C({subgroup})[T.{level}]"
        inter2 = f"C({subgroup})[T.{level}]:{exposure_var}"
        r = np.zeros(len(pname))

        if exposure_var in pname:
            r[pname.index(exposure_var)] = 1.0
        if inter1 in pname:
            r[pname.index(inter1)] = 1.0
        elif inter2 in pname:
            r[pname.index(inter2)] = 1.0

        tres = model.t_test(r)
        effect = float(tres.effect)
        se = float(tres.sd)
        df_res = model.df_resid
        if not np.isfinite(se) or se <= 0:
            return np.nan, np.nan, np.nan, np.nan
        tval = effect / se
        pval = 2*stats.t.sf(np.abs(tval), df=df_res)
        tcrit = stats.t.ppf(0.975, df=df_res)
        ci_low = effect - tcrit*se
        ci_up  = effect + tcrit*se
        return effect, pval, ci_low, ci_up

    results_ast, results_pst = [], []
    for lev in levs:
        n_sub = dfm[dfm[subgroup] == lev].shape[0]
        if n_sub < 50:
            print(f"跳过 {subgroup}-{lev}: 样本量不足 (n={n_sub})")
            continue

        est_ast, p_ast, lo_ast, up_ast = marginal_effect('Active_ScreenTime',  lev)
        est_pst, p_pst, lo_pst, up_pst = marginal_effect('Passive_ScreenTime', lev)

        results_ast.append({
            "subgroup_type": subgroup, "subgroup_level": lev,
            "estimate": est_ast, "p_value": p_ast,
            "ci_lower": lo_ast, "ci_upper": up_ast,
            "sample_size": n_sub
        })
        results_pst.append({
            "subgroup_type": subgroup, "subgroup_level": lev,
            "estimate": est_pst, "p_value": p_pst,
            "ci_lower": lo_pst, "ci_upper": up_pst,
            "sample_size": n_sub
        })

    return pd.DataFrame(results_ast), pd.DataFrame(results_pst)

# 逐个子组跑“单模型 + 交互”，然后提取边际效应用于画图
df_ast_list, df_pst_list = [], []
for sg in order:
    ast_i, pst_i = _fit_interaction_and_extract(df, sg)
    if len(ast_i): df_ast_list.append(ast_i)
    if len(pst_i): df_pst_list.append(pst_i)

df_ast = pd.concat(df_ast_list, ignore_index=True) if df_ast_list else pd.DataFrame(
    columns=["subgroup_type","subgroup_level","estimate","p_value","ci_lower","ci_upper","sample_size"])
df_pst = pd.concat(df_pst_list, ignore_index=True) if df_pst_list else pd.DataFrame(
    columns=["subgroup_type","subgroup_level","estimate","p_value","ci_lower","ci_upper","sample_size"])

print(f"边际效应结果（AST）条目数：{len(df_ast)}；（PST）条目数：{len(df_pst)}")

# ==========================
# 7. 绘图（保留你的双面板森林图形式与配色/标注）
# ==========================
# 统一 x 轴范围
all_estimates = pd.concat([df_ast['estimate'], df_pst['estimate']])
all_ci_lower  = pd.concat([df_ast['ci_lower'],  df_pst['ci_lower']])
all_ci_upper  = pd.concat([df_ast['ci_upper'],  df_pst['ci_upper']])
x_min = np.nanmin(all_ci_lower) - 0.05 if not all_ci_lower.empty else -0.5
x_max = np.nanmax(all_ci_upper) + 0.05 if not all_ci_upper.empty else  0.5

# 准备 Y 轴映射（与你原逻辑一致）
subgroup_label_pos = {}
y_tick_positions, y_tick_labels = [], []
plot_data_ast, plot_data_pst = [], []
current_y = 0
level_orders = {
    "Education":   ["Low", "Medium", "High"],
    "Loneliness":  ["Very Low", "Low", "High", "Very High"],
    "UrbanRural":  ["Urban", "Rural"],
    "Gender":      ["Male", "Female"],
    "Age_Group":   ["45-55", "55-65", "65+"],
    "Income_Group":["0-10000", "10000-20000", "20000+"],
    "Disease_Group":["0-3", "4-7", "8-11"],
    "SRH_Group":   ["Good", "Fair", "Poor"],
    "CESD_Group":  ["0-10", "11-20", "21-30"]
}
for subgroup in order:
    level_order = level_orders[subgroup]
    sub_ast = df_ast[df_ast["subgroup_type"] == subgroup].set_index("subgroup_level").reindex(level_order).reset_index()
    sub_pst = df_pst[df_pst["subgroup_type"] == subgroup].set_index("subgroup_level").reindex(level_order).reset_index()

    sub_ast = sub_ast.dropna(subset=['estimate'])
    sub_pst = sub_pst.dropna(subset=['estimate'])

    subgroup_label_pos[subgroup] = current_y - 0.3
    for i, lev in enumerate(level_order):
        y_pos = current_y - i
        row_ast = sub_ast[sub_ast["subgroup_level"] == lev]
        row_pst = sub_pst[sub_pst["subgroup_level"] == lev]
        if not row_ast.empty: plot_data_ast.append((row_ast.iloc[0], y_pos))
        if not row_pst.empty: plot_data_pst.append((row_pst.iloc[0], y_pos))
        y_tick_positions.append(y_pos)
        y_tick_labels.append(lev)
    current_y = current_y - len(level_order) - 1.5

# 画图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 12),sharey=False)

for row, y_pos in plot_data_ast:
    color = 'red' if (pd.notnull(row["p_value"]) and row["p_value"] < 0.05) else 'black'
    ax1.errorbar(row["estimate"], y_pos,
                 xerr=[[row["estimate"] - row["ci_lower"]], [row["ci_upper"] - row["estimate"]]],
                 fmt='o', color=color, ecolor=color, elinewidth=2, capsize=5, markersize=8, zorder=3)

for subgroup in order:
    if subgroup in subgroup_label_pos:
        ax1.text(x_min + 0.02, subgroup_label_pos[subgroup], subgroup, fontsize=12, fontweight='bold',
                 ha='left', va='center', color='darkblue', zorder=4)
ax1.axvline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.set_yticks(y_tick_positions)
ax1.set_yticklabels(y_tick_labels)
ax1.set_xlim(x_min, x_max)
ax1.set_xlabel("Effect Size (95% CI)", fontsize=14)
ax1.set_title("Active Screen Using (ASU) Effects on Cognition", fontsize=16, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3)
ax1.invert_yaxis()

for row, y_pos in plot_data_pst:
    color = 'red' if (pd.notnull(row["p_value"]) and row["p_value"] < 0.05) else 'black'
    ax2.errorbar(row["estimate"], y_pos,
                 xerr=[[row["estimate"] - row["ci_lower"]], [row["ci_upper"] - row["estimate"]]],
                 fmt='s', color=color, ecolor=color, elinewidth=2, capsize=5, markersize=8, zorder=3)

for subgroup in order:
    if subgroup in subgroup_label_pos:
        ax2.text(x_min + 0.02, subgroup_label_pos[subgroup], subgroup, fontsize=12, fontweight='bold',
                 ha='left', va='center', color='darkblue', zorder=4)
ax2.axvline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.set_yticks(y_tick_positions)
ax2.set_yticklabels(y_tick_labels)
ax2.set_xlim(x_min, x_max)
ax2.set_xlabel("Effect Size (95% CI)", fontsize=14)
ax2.set_title("Passive Screen Using (PSU) Effects on Cognition", fontsize=16, fontweight='bold', pad=20)
ax2.grid(True, alpha=0.3)
ax2.invert_yaxis()

plt.tight_layout()
plt.subplots_adjust(top=0.95, wspace=0.3)



from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=10, label='AST'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='black', markersize=10, label='PST'),
    Line2D([0], [0], color='red', lw=3, label='Significant (p < 0.05)'),
    Line2D([0], [0], color='black', lw=3, label='Non-significant')
]
fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.02),
           ncol=4, frameon=True, fontsize=12)

plt.savefig(os.path.join(RESULT_DIR, "parallel_forest_plot_AST_PST_2018to2020_weighted.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# ==========================
# 8. 输出结果摘要 & CSV
# ==========================
print("\n" + "=" * 60)
print("分析结果摘要 - AST 和 PST 的亚组边际效应（2018→2020，加权交互）")
print("=" * 60)

print("\nActive Screen Time (AST) 边际效应:")
for subgroup in order:
    sub_results = df_ast[df_ast["subgroup_type"] == subgroup]
    if len(sub_results) > 0:
        print(f"\n{subgroup}:")
        for _, row in sub_results.iterrows():
            sig_star = " *" if (pd.notnull(row['p_value']) and row['p_value'] < 0.05) else ""
            print(f"  {row['subgroup_level']}: β={row['estimate']:.4f} ({row['ci_lower']:.4f}, {row['ci_upper']:.4f}) "
                  f"p={row['p_value']:.4f}{sig_star} (n={int(row['sample_size'])})")

print("\n" + "-" * 50)

print("\nPassive Screen Time (PST) 边际效应:")
for subgroup in order:
    sub_results = df_pst[df_pst["subgroup_type"] == subgroup]
    if len(sub_results) > 0:
        print(f"\n{subgroup}:")
        for _, row in sub_results.iterrows():
            sig_star = " *" if (pd.notnull(row['p_value']) and row['p_value'] < 0.05) else ""
            print(f"  {row['subgroup_level']}: β={row['estimate']:.4f} ({row['ci_lower']:.4f}, {row['ci_upper']:.4f}) "
                  f"p={row['p_value']:.4f}{sig_star} (n={int(row['sample_size'])})")

# 保存详细结果
df_ast.to_csv(os.path.join(RESULT_DIR, "AST_marginal_effects_2018to2020_weighted.csv"),
              index=False, encoding='utf-8-sig')
df_pst.to_csv(os.path.join(RESULT_DIR, "PST_marginal_effects_2018to2020_weighted.csv"),
              index=False, encoding='utf-8-sig')
print("\n详细结果已保存：")
print("  - parallel_forest_plot_AST_PST_2018to2020_weighted.png")
print("  - AST_marginal_effects_2018to2020_weighted.csv")
print("  - PST_marginal_effects_2018to2020_weighted.csv")
