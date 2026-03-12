# 屏幕使用与认知功能研究代码库

本代码库包含分析屏幕使用（主动/被动）对认知功能影响的完整研究代码，使用CHARLS（中国健康与养老追踪调查）数据进行分析。

## 项目概述

本研究探讨主动屏幕使用（AST）和被动屏幕使用（PST）对中老年人群认知功能的影响，包括：
- 描述性统计与基线特征分析
- 因果效应估计（MSM-GEE）
- 中介效应分析（SEM）
- 异质性分析
- 稳健性检验

## 文件结构

| 文件名 | 功能描述 |
|--------|----------|
| `研究样本基线特征汇总表11.25.py` | 生成研究样本基线特征汇总表，按AST/PST分组统计 |
| `折线变化率图.py` | 绘制认知得分随时间变化的折线图和相对变化率图 |
| `因果效应估计表（tost检验）.py` | 使用MSM-GEE估计因果效应，并包含TOST等效性检验 |
| `因果效应森林图 12.3.py` | 绘制绝对因果均值（ACM）森林图，包含多种稳健性分析 |
| `异质性分析森林图12.10.py` | 异质性分析，绘制不同亚组效应的森林图 |
| `中介分析.py` | 使用回归方法进行因果中介分析 |
| `SEM修改版.py` | 结构方程模型（SEM）分析，包含并联中介和效应分解 |
| `output_standardized(3)(1).xlsx` | 标准化后的输入数据文件 |

## 依赖库

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn semopy openpyxl
```

## 数据要求

输入数据应为Excel格式，包含以下核心变量：
- `ID`: 个体识别码
- `wave`: 调查波次（3=2015, 4=2018, 5=2020）
- `AST`: 主动屏幕使用得分
- `PST`: 被动屏幕使用得分
- `new29`/`total_cognitionnew`: 认知得分
- 协变量：年龄、性别、教育、城乡、收入、慢病数等

## 使用说明

### 1. 基线特征分析
```bash
python 研究样本基线特征汇总表11.25.py
```
生成 `baseline_table_by_AST_PST.xlsx`

### 2. 描述性趋势图
```bash
python 折线变化率图.py
```
生成 `standardized_large_font_layout.png`

### 3. 因果效应估计
```bash
python 因果效应估计表（tost检验）.py
```
输出：
- `Table2_MSM_GEE_effects.csv/xlsx` - 主效应表
- `Table2_TOST_PST.csv/xlsx` - TOST等效性检验
- `Table2_MSM_TOST.png` - 结果可视化

### 4. 绝对因果均值与森林图
```bash
python 因果效应森林图 12.3.py
```
输出目录：`因果效应森林图12.3/`
- ACM主结果图
- 权重诊断图
- 多种稳健性分析结果（PSM、E-value、负对照等）

### 5. 异质性分析
```bash
python 异质性分析森林图12.10.py
```
输出目录：`heterogeneity_results_v2/`
- `parallel_forest_plot_AST_PST_2018to2020_weighted.png` - 异质性森林图
- AST/PST边际效应CSV文件

### 6. 中介分析
```bash
python 中介分析.py
```
生成 `mediation_Ew4_Mw5_Yw5_controlYw4.xlsx`

### 7. 结构方程模型
```bash
python SEM修改版.py --data output_standardized(3)(1).xlsx --outcome new29
```
生成 `Table3_SEM_parameter_summary.xlsx`，包含：
- Panel A: 结构路径表
- Panel B: 效应分解
- Fit Indices: 模型拟合指标
- Path Coefficients: 全参数表

## 分析方法概述

### 因果推断
- **边际结构模型（MSM）** + **广义估计方程（GEE）**
- 稳定化逆概率加权（IPTW）+ 逆概率删失加权（IPCW）
- 权重截断：1%-99%分位数

### 中介分析
- 方法1：回归框架下的因果中介分析
- 方法2：结构方程模型（SEM）
- 并联中介：抑郁、社会隔离、家庭支持、生活方式等12个中介变量

### 稳健性检验
- 不同权重截断
- 不同协变量集
- 倾向评分匹配（PSM）
- E-value（未控制混杂敏感性）
- 负对照结局
- 反向因果检验

## 变量说明

| 变量名 | 说明 |
|--------|------|
| AST | 主动屏幕使用（Active Screen Time） |
| PST | 被动屏幕使用（Passive Screen Time） |
| new29 | 29题认知得分 |
| cesd | 抑郁量表（CESD-10） |
| chronicnum | 慢病数量 |
| social | 社会参与得分 |

## 引用

如使用本代码，请引用相关论文。