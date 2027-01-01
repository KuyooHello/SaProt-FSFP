<div align="center">

# SaProt-FSFP

**基于 SaProt-650M 的小样本蛋白质定向进化排序微调与多突变组合设计工具链**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Backbone](https://img.shields.io/badge/Backbone-SaProt--650M-0D9488)](https://huggingface.co/westlake-repl/SaProt_650M_PDB)
[![Demo](https://img.shields.io/badge/Synthetic%20Demo-120%20aa-2563EB)](examples/)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

<p align="center">
  <img src="assets/fig1_closed_loop.png" width="96%" alt="SaProt-FSFP Closed-Loop Protein Engineering Overview" />
</p>

**SaProt-FSFP**（*Few-Shot Fitness Prediction & Combinatorial Design with SaProt*）面向真实湿实验迭代场景：当目标蛋白仅有**几十条跨轮次、不同测定口径的湿实验数据**时，融合三维结构离散表征（Foldseek `3Di`）、同源多序列比对进化保守度（`MSA-GEMME`）与近邻家族 DMS 辅助任务，对 **SaProt-650M** 进行一阶元学习预热与轻量 `LoRA`（约 `1.83%` 可训练参数）排序微调，并通过**全局氨基酸去偏置**、**双向路径条件上位性打分**、**三维空间距离与置信度过滤**以及**跨底盘引物复用设计**，输出可直接用于下一轮湿实验建库的候选清单与全序列 `L × 19` 饱和突变图谱。

> **数据与保密说明**：本仓库仅开源通用算法与工程代码。[`examples/`](examples/) 目录下全部序列、结构坐标、同源比对与多批次实验表均为**随机生成的 `120 aa` 纯合成示例数据**，仅用于演示数据格式与端到端运行流程，不包含任何真实课题序列或未发表湿实验结果。

---

## 目录

- [一、设计背景：小样本定向进化中的四类实际问题](#一设计背景小样本定向进化中的四类实际问题)
- [二、整体流程：从三维结构到下一轮实验板单](#二整体流程从三维结构到下一轮实验板单)
- [三、核心算法机制](#三核心算法机制)
- [四、仓库结构与脚本职责](#四仓库结构与脚本职责)
- [五、输入数据规范（多批次 CSV 与 JSON 配置）](#五输入数据规范多批次-csv-与-json-配置)
- [六、快速开始（120 aa 合成示例复现）](#六快速开始120-aa-合成示例复现)
- [七、迁移到自有蛋白质的操作指引](#七迁移到自有蛋白质的操作指引)

---

## 一、设计背景：小样本定向进化中的四类实际问题

在多轮蛋白质工程改造中，直接套用常规监督回归或零样本蛋白质语言模型（PLM）往往会遇到以下落差：

1. **跨批次测定口径与起始底盘不一致**：早期粗筛可能只有名次（`1, 2, 3...`），中期复筛测液相产物峰面积（数值越高越好），后期高活性底盘改测底物残留量（数值越低越好），且各轮实验围绕不同的母本底盘（Parent Scaffold）展开，无法直接拼成同一标尺做均方误差（MSE）回归。
2. **小样本微调易产生全局氨基酸偏好漂移**：在几十条样本上微调大模型时，模型容易对训练集中偶然高频出现的目标残基产生系统性高估（例如无差别抬高换成某几种极性或带电氨基酸的得分），导致全序列扫描榜单被假阳性偏置占据。
3. **多位点组合存在非加性上位性（Epistasis）**：野生型背景下各自有益的两个单点突变，叠加到同一底盘后可能因局部构象耦合或空间拥挤发生负协同；仅靠单点边际得分线性相加难以评估高阶组合。
4. **湿实验建库受三维结构安全性与引物成本约束**：候选设计既要避开催化活性位点、低置信柔性环区（低 `pLDDT`）及残基间近距离空间碰撞（`Cα` 距离过近），又需要在多底盘并行推进时尽量复用同一批定点突变引物。

---

## 二、整体流程：从三维结构到下一轮实验板单

<p align="center">
  <img src="assets/fig2_pipeline_flow.png" width="98%" alt="SaProt-FSFP Four-Stage Pipeline" />
</p>

整套工具链拆分为四个首尾衔接的阶段：

- **`a` 结构编码与同源进化先验（Structure & MSA prior）**  
  读取 AlphaFold 3 / PDB / mmCIF 结构文件，调用 Foldseek 提取逐残基 `3Di` 结构字母并拼成 `AA + 3Di` 序列；对 `pLDDT` 低于阈值（默认 `< 70`）的柔性区自动掩码为 `#`，防止不可靠局部构象误导模型，同时提取残基 `Cα` 坐标矩阵。另一路从同源 MSA 计算序列相似性重加权有效深度（`Meff`）与位点进化保守度，生成全序列 `L × 19` 的 `GEMME` 进化伪标签。
- **`b` 元学习预热与双分支 LoRA 排序微调（Meta-LoRA ranking）**  
  冻结 `SaProt-650M` 主干权重，仅在最后 6 层 Transformer 注意力模块（`query / key / value / dense`）挂载 `r = 16` 的 `LoRA` 适配器（可训练参数约 `1.83%`）。`Full_FSFP` 分支先在 `GEMME` 伪标签与同源家族 DMS 辅助任务上执行一阶元学习（`FOMAML`），并由目标湿实验数据的分层 5 折交叉验证（`MCCV`）执行两道早停门控：**Gate-1** 监控元学习步数防止辅助任务过拟合，**Gate-2** 搜索目标集最优微调步数 `T*`，最后在全量湿实验数据上训练 5 个随机种子的集成模型；同时保留不经元学习的直接微调集成（`Quick`）用于双模型一致性交叉核验。
- **`c` 全序列扫描与全局氨基酸去偏置（AA-bias calibration）**  
  在指定突变底盘上一次前向计算出 `L × 20` 对数似然差矩阵，统计 `20` 种目标氨基酸在全蛋白非保护位点上的列均值漂移并做中心化扣除，消除小样本微调带来的全局残基偏好，结合集成均值与不确定性上界（`UCB = mean + β · std`）筛选双模型共识热点。
- **`d` 三维空间过滤与引物复用排板（3D filter & shortlist）**  
  强制跳过催化与底物结合保护位点，过滤 `pLDDT < 80` 或与底盘已有突变位点 `Cα < 5.0 Å` 的空间近邻组合，限制单一位点入选数量以保证位点多样性，并统计多底盘候选之间的共享新增突变，方便合并订购定点突变引物。

---

## 三、核心算法机制

<p align="center">
  <img src="assets/fig3_core_mechanisms.png" width="98%" alt="Core Mechanisms: Multi-Batch Parent-Anchored ListMLE and Bidirectional Path Epistasis" />
</p>

### a. 异构多批次母本归零排序（Multi-batch parent-anchored ListMLE）

不同实验批次拥有各自的反应体系和评价指标。框架不强行对齐跨批次的绝对读数，而是按 `batch_id` 独立构建批内偏序有向无环图（DAG）：

- **母本归零锚定**：将每个批次 $b$ 的起始母本序列 $P_b$ 编码为该批上下文基准，强制固定母本相对得分为零：$s(P_b \mid P_b) = 0$。批内高于母本的突变体自然落入正值区间，劣于母本的落入负值区间。
- **异构指标统一转偏序**：自动将 `value`（数值越大越优）、`value_low`（数值越小越优，如底物残留量）、`rank`（名次越小越优）以及可选的 `better_than` 显式对比关系转换为批内严格优劣边 $u \succ v$。
- **批内有序链采样与 ListMLE 优化**：训练时在各批次 DAG 内采样长度为 $n$ 的全序链 $(y_{\pi_1} \succ y_{\pi_2} \succ \dots \succ y_{\pi_n})$，仅对批内相对顺序计算 `ListMLE` 损失：

$$\mathcal{L}_{\text{ListMLE}}(\mathbf{s}) = -\sum_{k=1}^{n} \log \frac{\exp(s_{\pi_k})}{\sum_{j=k}^{n} \exp(s_{\pi_j})}$$

### b. 双向路径条件上位性打分（Bidirectional path-conditional epistasis）

当在某底盘 $P$ 上同时引入两个新增突变 $(A, B)$（或评估相对母本跨越多步的高阶突变体）时，单次野生型掩码近似无法反映 $A$ 与 $B$ 之间的相互影响。`run_path_epistasis_design.py` 显式构造两条对称演化路径并取平均：

$$S_{\text{path}}(A, B \mid P) = \frac{1}{2}\Big[\big(\Delta(A \mid P) + \Delta(B \mid P+A)\big) + \big(\Delta(B \mid P) + \Delta(A \mid P+B)\big)\Big]$$

- **正向路径**（$P \to P+A \to P+A+B$）：先评估 $A$ 在底盘 $P$ 上的边际增益，再将 $A$ 写入序列上下文（保持 `3Di` 结构骨架不变），在 $P+A$ 新上下文中评估 $B$ 的条件增益。
- **反向路径**（$P \to P+B \to P+B+A$）：对称交换引入顺序，消除人为指定单一路线带来的顺序偏差。
- **显存优化反传**：训练阶段对同一 mini-batch 内共享相同中间态序列的样本做上下文去重与梯度检查点（Gradient Checkpointing）重计算，单张 24G/48G 显卡即可对多步路径组合直接反传 `ListMLE` 梯度。

---

## 四、仓库结构与脚本职责

```text
SaProt-FSFP/
├── step1_structure_to_saprot.py     # 结构预处理：PDB/mmCIF -> AA+3Di JSON、低 pLDDT 掩码与 CSV 校验
├── build_homolog_msa.py             # 同源比对构建：从离线 AF3 JSON 或 MMseqs2 接口提取定长同源 MSA
├── compute_gemme_from_msa.py        # 进化先验计算：Meff 序列重加权 + 位点保守度 -> L x 19 GEMME 伪标签
├── step2_train_and_predict_fsfp.py  # 核心引擎：LoRA 评分器、多批次 ListMLE、FOMAML 门控与多底盘推荐
├── run_holdout_benchmark.py         # 留出集盲测：对比 Zero-Shot / Quick / MTL_noMSA / Full_FSFP 排序指标
├── run_path_epistasis_design.py     # 进阶设计主流程：JSON 配置驱动、双向路径上位性、去偏置与引物复用统计
├── run_multi_track_design.py        # 多轨道稳健设计：Full_FSFP + Quick + WT-Guard 三重共识排板
├── scan_on_scaffold.py              # 单底盘快速扩展：复用已缓存集成权重扫描底盘 +1 / +2 组合突变
├── rank_all_sites_19aa.py           # 饱和图谱导出：复用缓存权重秒级导出 L x 19 全表、L x 20 热图与 Excel
├── examples/                        # 120 aa 纯合成端到端示例数据（零真实序列）
│   ├── toy_wt.fasta                 # 合成 120 aa 野生型序列
│   ├── toy_wt_prepared.json         # 合成 AA+3Di 编码、pLDDT 与 Cα 三维坐标
│   ├── toy_msa.fasta                # 合成同源多序列比对（61 条等长序列）
│   ├── toy_gemme.csv                # 合成 120 x 19 = 2,280 条单突变进化伪标签
│   ├── toy_aux_dms/                 # 2 个合成近邻同源蛋白 DMS 辅助任务
│   ├── toy_multibatch_assays.csv    # 覆盖 value / rank / value_low 四批次的 36 条合成湿实验记录
│   ├── toy_holdout.csv              # 与训练集零重叠的 9 条独立留出测试集
│   └── demo_config.json             # 路径上位性与多底盘设计示例配置文件
└── requirements.txt                 # Python 依赖声明
```

| 使用场景 | 推荐入口脚本 | 主要产出 |
|---|---|---|
| 首次处理新蛋白结构与校验实验表 | `step1_structure_to_saprot.py` | `prepared_wt.json`（含 `sa_seq`、`plddt`、`ca_coords`） |
| 准备同源序列与进化保守度先验 | `build_homolog_msa.py` → `compute_gemme_from_msa.py` | 定长 `MSA` 与 `L × 19` `GEMME` 伪标签 CSV |
| 验证模型在未见突变批次上的泛化排序能力 | `run_holdout_benchmark.py` | 四种消融模式在留出集上的 `Spearman ρ` / `Pairwise Acc` / `NDCG` |
| **正式生成下一轮多底盘湿实验候选板单** | `run_path_epistasis_design.py` | 去偏置单步榜、双向路径双步榜、跨轨道引物复用总表与缓存权重 |
| 查看任意底盘全蛋白 `L × 19` 饱和替换景观 | `rank_all_sites_19aa.py` | 按位点汇总表、全局总榜、`L × 20` 热图矩阵与多页签 `.xlsx` |
| 叠加野生型背景保护（`WT-Guard`）做稳健筛选 | `run_multi_track_design.py` | `0.4 Full + 0.4 Quick + 0.2 WT-Guard` 多轨道共识候选表 |

---

## 五、输入数据规范（多批次 CSV 与 JSON 配置）

### 1. 异构多批次湿实验表（CSV）

所有训练与评测脚本统一读取同一格式的 CSV（完整示例见 [`examples/toy_multibatch_assays.csv`](examples/toy_multibatch_assays.csv)）：

| 列名 | 是否必填 | 含义说明 | 示例值 |
|---|---|---|---|
| `batch_id` | 必填 | 实验批次标识；排序损失仅在相同 `batch_id` 内计算 | `batch1_wt`、`batch4_substrate_left` |
| `parent` | 必填 | 该批次所有实验共享的参考母本（`WT` 或已有突变底盘） | `WT`、`F18L:L35V`、`R52W` |
| `mutant` | 必填 | 相对于野生型（1-based）的完整突变名，多位点以 `:` 分隔 | `F18H`、`F18L:L35V:R52W`、`WT` |
| `metric_type` | 必填 | `value`（越大越优）/ `value_low`（越小越优）/ `rank`（1 最优）/ `none`（仅用 `better_than`） | `value`、`value_low`、`rank` |
| `raw_score` | 条件必填 | 实验测定读数或名次；未合成成功或受干扰废点请直接在清洗阶段剔除 | `6.3`、`1.1`、`1` |
| `better_than` | 可选 | 分号分隔的同批次弱势突变名，用于补充无精确数值时的局部优劣关系 | `F64S:D102T;WT` |
| `note` | 可选 | 实验备注（不参与计算） | `synthetic residual substrate 1` |

```csv
batch_id,parent,mutant,metric_type,raw_score,note
batch1_wt,WT,F18H,value,6.3,synthetic single panel 1
batch1_wt,WT,WT,value,0.0,synthetic WT anchor
batch3_rank_panel,F18L:L35V,F18L:L35V:R52W,rank,1,synthetic rank 1
batch3_rank_panel,F18L:L35V,F18L:L35V,rank,9,double mutant parent anchor
batch4_substrate_left,R52W,F18L:R52W,value_low,1.1,synthetic residual substrate 1
batch4_substrate_left,R52W,R52W,value_low,7.5,single mutant parent anchor
```

### 2. 多底盘设计配置文件（JSON）

`run_path_epistasis_design.py` 支持通过单个 JSON 文件统一管理数据路径、目标底盘与结构过滤阈值（示例见 [`examples/demo_config.json`](examples/demo_config.json)）：

- `scaffolds`：本轮准备并行推进的起始突变底盘列表（如 `["F18L:L35V", "R52W"]`）。
- `protected_positions`：1-based 催化活性中心或底物结合关键位点，全流程禁止突变。
- `partner_mutations` / `hotspot_positions`：用于双向路径双步组合扫描的优选单点池与重点关注位点。
- `min_ca_dist` / `min_plddt`：最小空间 `Cα` 安全距离（默认 `5.0 Å`）与最低局部结构置信度（默认 `80.0`）。
- `shortlist_per_track`：每个底盘轨道最终保留的候选突变数量。

---

## 六、快速开始（120 aa 合成示例复现）

### 1. 环境准备

建议使用 Python 3.10+ 与支持 `bfloat16` 的 CUDA GPU（首次运行会自动从 HuggingFace 下载 [`westlake-repl/SaProt_650M_PDB`](https://huggingface.co/westlake-repl/SaProt_650M_PDB) 权重；国内网络环境可提前设置 `export HF_ENDPOINT=https://hf-mirror.com`）：

```bash
pip install -r requirements.txt
```

### 2. 从同源 MSA 生成 GEMME 进化伪标签

```bash
python compute_gemme_from_msa.py \
  --msa_fasta examples/toy_msa.fasta \
  --out_csv examples/toy_gemme.csv \
  --eval_csv examples/toy_multibatch_assays.csv \
  --eval_batch batch1_wt
```

### 3. 零泄漏留出集盲测（对比四组消融基线）

将 `examples/toy_holdout.csv` 完全隔离在训练与早停门控之外，一次性对比 `Zero-Shot`、`Quick`（直接微调）、`MTL_noMSA`（仅近邻 DMS 预热）与 `Full_FSFP`（`DMS + MSA + GEMME` 完整元学习）：

```bash
python run_holdout_benchmark.py \
  --wt_json examples/toy_wt_prepared.json \
  --train_csv examples/toy_multibatch_assays.csv \
  --holdout_csv examples/toy_holdout.csv \
  --aux_dms_dir examples/toy_aux_dms \
  --msa_fasta examples/toy_msa.fasta \
  --gemme_csv examples/toy_gemme.csv \
  --out_dir outputs_holdout_demo
```

### 4. 双向路径上位性训练与多底盘候选设计

运行主设计流程，训练双分支 5 种子集成模型（权重自动缓存至 `outputs_path_epistasis_demo/cached_models/`），输出各底盘去偏置候选表与跨底盘引物复用清单：

```bash
python run_path_epistasis_design.py \
  --config examples/demo_config.json \
  --out_dir outputs_path_epistasis_demo
```

### 5. 秒级导出全蛋白 `L × 19` 饱和突变图谱与去偏置审计

直接复用上一步缓存的集成权重（无需重新训练），对一个或多个底盘做全序列 `19` 种氨基酸饱和扫描，在终端打印全局氨基酸偏好审计表，并导出 `L × 20` 热图矩阵与汇总 Excel：

```bash
python rank_all_sites_19aa.py \
  --wt_json examples/toy_wt_prepared.json \
  --scaffold "WT,R52W,F18L:L35V" \
  --positions all \
  --csv examples/toy_multibatch_assays.csv \
  --gemme_csv examples/toy_gemme.csv \
  --model_dir outputs_path_epistasis_demo \
  --protected_positions "25,58,90" \
  --out_dir outputs_saturation_demo
```

### 6. 可选工作流：多轨道 `WT-Guard` 设计与单底盘追加扫描

```bash
# Full_FSFP + Quick + WT-Guard 三重共识多轨道排板
python run_multi_track_design.py \
  --wt_json examples/toy_wt_prepared.json \
  --csv examples/toy_multibatch_assays.csv \
  --aux_dms_dir examples/toy_aux_dms \
  --msa_fasta examples/toy_msa.fasta \
  --gemme_csv examples/toy_gemme.csv \
  --track_scaffolds "F18L:L35V,R52W" \
  --protected_positions "25,58,90" \
  --out_dir outputs_multi_track_demo

# 在已有缓存模型上单独对某一新底盘扫描 +1 / +2 组合突变
python scan_on_scaffold.py \
  --scaffold "R52W" \
  --wt_json examples/toy_wt_prepared.json \
  --csv examples/toy_multibatch_assays.csv \
  --aux_dms_dir examples/toy_aux_dms \
  --gemme_csv examples/toy_gemme.csv \
  --protected_positions "25,58,90" \
  --out_dir outputs_scaffold_demo
```

---

## 七、迁移到自有蛋白质的操作指引

将本工具链应用到新的目标蛋白时，按以下四步准备输入即可：

1. **提取结构 `3Di` 序列与三维坐标**（需预装 `foldseek`，可通过 `conda install -c conda-forge -c bioconda foldseek` 安装）：
   ```bash
   python step1_structure_to_saprot.py \
     --pdb your_af3_model.cif \
     --ref_fasta your_wt.fasta \
     --csv your_multibatch_assays.csv \
     --plddt_thresh 70.0 \
     --out prepared_wt.json
   ```
   该步骤会自动核对结构残基与参考 `FASTA` 是否逐位一致，并校验湿实验 CSV 中的所有野生型残基字母和位点编号。

2. **构建定长同源 MSA 并计算进化伪标签**：
   ```bash
   # 方式 A：直接从 AlphaFold 3 输出的 data.json 离线提取 unpairedMsa
   python build_homolog_msa.py --wt_json prepared_wt.json --af3_json your_af3_data.json --out target_msa.fasta

   # 方式 B：联网调用 ColabFold MMseqs2 接口检索同源序列
   python build_homolog_msa.py --wt_json prepared_wt.json --out target_msa.fasta

   # 计算 L x 19 GEMME 进化伪标签
   python compute_gemme_from_msa.py --msa_fasta target_msa.fasta --out_csv gemme_scores.csv
   ```

3. **（可选）挂载近邻同源 DMS 辅助目录**：若 [ProteinGym](https://proteingym.org/) 或公开文献中有同家族酶的深度突变扫描表，可整理为包含 `mutant, DMS_score, wt_seq, sa_seq` 四列的 CSV 放入同一文件夹，通过 `--aux_dms_dir` 传入参与 `FOMAML` 元学习预热；若暂无近邻 DMS，仅提供 `--msa_fasta` 与 `--gemme_csv` 同样可正常完成进化任务预热。

4. **留出集检验与生成下一轮实验板单**：建议先抽取最近一批独立湿实验作为 `--holdout_csv` 运行 `run_holdout_benchmark.py`，确认微调模型优于 `Zero-Shot` 基线后，再复制 [`examples/demo_config.json`](examples/demo_config.json) 填入自有底盘、催化保护位点与建库孔数，运行 `run_path_epistasis_design.py` 与 `rank_all_sites_19aa.py`。

---

## 致谢与参考

- 结构感知蛋白质语言模型底座：[SaProt: Protein Language Modeling with Structure-aware Vocabulary](https://github.com/westlake-repl/SaProt)（Su et al., *ICLR 2024*）
- 小样本蛋白质适应度元学习与排序微调思路：FSFP（*Few-Shot Fitness Prediction*, *Nature Communications 2024*）
- 同源进化保守度打分思想：GEMME（Laine et al., *Molecular Biology and Evolution 2019*）

## License

本项目采用 [MIT License](LICENSE) 开源许可。
