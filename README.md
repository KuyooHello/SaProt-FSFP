<div align="center">

# SaProt-FSFP

**基于 SaProt-650M 的小样本蛋白质突变排序微调与多底盘组合设计工具**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Backbone](https://img.shields.io/badge/Backbone-SaProt--650M-0D9488)](https://huggingface.co/westlake-repl/SaProt_650M_PDB)
[![Demo](https://img.shields.io/badge/Synthetic%20Demo-120%20aa-2563EB)](examples/)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

<p align="center">
  <img src="assets/fig1_closed_loop.png" width="96%" alt="SaProt-FSFP Closed-Loop Protein Engineering Overview" />
</p>

**SaProt-FSFP**（*Few-Shot Fitness Prediction & Combinatorial Design with SaProt*）面向实际湿实验酶改造场景：当目标蛋白只有**几十条分批测定、指标不一的湿实验数据**时，结合蛋白三维结构信息（Foldseek `3Di`）、同源序列进化保守度（`MSA-GEMME`）与近源蛋白公开突变数据，对 **SaProt-650M** 做元学习初始化与轻量 `LoRA` 微调（仅训练约 `1.83%` 参数）。在此基础上，通过**消除特定氨基酸整体打分虚高（去偏置）**、**正反双向突变路径组合打分**、**三维空间距离与结构置信度过滤**以及**多底盘共享引物筛选**，生成下一轮湿实验候选名单和全蛋白 `L × 19` 饱和突变预测表。

> **数据与保密说明**：本仓库仅开源通用算法与工程代码。[`examples/`](examples/) 目录下全部序列、结构坐标、同源比对与多批次实验表均为**随机生成的 `120 aa` 纯合成示例数据**，仅用于演示数据格式与端到端运行流程，不包含任何真实课题序列或未发表湿实验结果。

---

## 目录

- [一、设计背景：湿实验迭代中的四类常见问题](#一设计背景湿实验迭代中的四类常见问题)
- [二、整体流程：从三维结构到下一轮实验名单](#二整体流程从三维结构到下一轮实验名单)
- [三、核心方法说明](#三核心方法说明)
- [四、仓库结构与脚本职责](#四仓库结构与脚本职责)
- [五、输入数据规范（多批次 CSV 与 JSON 配置）](#五输入数据规范多批次-csv-与-json-配置)
- [六、快速开始（120 aa 合成示例复现）](#六快速开始120-aa-合成示例复现)
- [七、迁移到自有蛋白质的操作指引](#七迁移到自有蛋白质的操作指引)

---

## 一、设计背景：湿实验迭代中的四类常见问题

在多轮蛋白质改造中，直接套用普通数值回归或零样本蛋白质语言模型（Zero-Shot PLM），通常会遇到四个实际问题：

1. **不同批次的测试指标和起始底盘不统一**：前几轮粗筛可能只记了名次（`1, 2, 3...`），中间几轮测液相产物峰面积（数值越大越好），后面换了高活性突变体作新底盘又改测底物剩余量（数值越小越好）。不同批次的单位和基准都不一样，没法直接拼在一起做普通数值回归。
2. **样本少时微调容易“偏爱”某几种氨基酸**：只有几十条实验数据时，微调大模型很容易对训练集里偶然出现较多的目标氨基酸产生整体偏好（例如不管在哪个位点，只要换成某几种带电或极性氨基酸就给高分），导致全蛋白扫描排在前面的候选扎堆出现假阳性。
3. **多个单点好突变合在一起未必更好**：两个在野生型上各自有效的单点突变，同时加到同一底盘上时，可能因空间挤占或局部构象变化而互相干扰；只把单点得分简单相加，很难挑出真正合得来的多突变组合。
4. **挑候选还要兼顾结构安全性与引物成本**：设计湿实验突变体时，既要避开催化活性中心、结构预测不准的柔性区（低 `pLDDT`）以及空间距离过近的突变对（`Cα` 过近），又希望在多个底盘并行推进时尽量共用同一批定点突变引物，减少合成开销。

---

## 二、整体流程：从三维结构到下一轮实验名单

<p align="center">
  <img src="assets/fig2_pipeline_flow.png" width="98%" alt="SaProt-FSFP Four-Stage Pipeline" />
</p>

整套流程分为四个衔接阶段（对应上图 `a → b → c → d`）：

- **`a` 结构编码与同源进化参考分（Structure & MSA prior）**  
  读取 AlphaFold 3 / PDB / mmCIF 结构文件，调用 Foldseek 提取每个残基的 `3Di` 结构字母并拼成 `AA + 3Di` 序列；对结构置信度较低的柔性区（默认 `pLDDT < 70`）自动将结构位掩码为 `#`，避免不可靠的局部结构误导模型，同时提取残基 `Cα` 三维坐标。另一路从同源多序列比对（MSA）对相似序列去冗余加权并统计位点保守度，生成全蛋白 `L × 19` 的 `GEMME` 进化参考分。
- **`b` 辅助任务预热与双分支 LoRA 排序微调（Meta-LoRA ranking）**  
  冻结 `SaProt-650M` 主干权重，仅在最后 6 层注意力模块（`query / key / value / dense`）上挂载 `r = 16` 的 `LoRA` 参数（可训练参数约 `1.83%`）。主分支（`Full_FSFP`）先在进化参考分与近源蛋白公开 DMS 数据上做元学习初始化（`FOMAML`），再通过目标湿实验数据的分层 5 折交叉验证（`MCCV`）自动控制训练步数（先防止在辅助任务上过拟合，再搜索目标数据上的最佳微调步数 `T*`），最后用 5 个随机种子训练集成模型；同时保留不经辅助预热、直接微调的分支（`Quick`）用于双模型交叉核验。
- **`c` 全蛋白扫描与氨基酸打分去偏置（AA-bias calibration）**  
  在指定底盘上一次前向算出全蛋白各位置换成 `20` 种氨基酸的得分表，统计每种目标氨基酸在全序列非保护位点上的平均偏移量并做列均值扣除，消除小样本微调带来的特定氨基酸整体虚高；再结合 5 个种子模型的均值与标准差（`UCB = mean + β · std`）筛出双模型一致看好的热点。
- **`d` 三维空间过滤与共享引物排板（3D filter & shortlist）**  
  自动跳过催化与底物结合保护位点，剔除结构置信度偏低（默认 `pLDDT < 80`）或与底盘已有突变位点距离过近（默认 `Cα < 5.0 Å`）的组合，限制同一位置入选数量以保证位点分散度，并汇总不同底盘之间可复用的共享突变引物。

---

## 三、核心方法说明

<p align="center">
  <img src="assets/fig3_core_mechanisms.png" width="98%" alt="Core Mechanisms: Multi-Batch Parent-Anchored ListMLE and Bidirectional Path Epistasis" />
</p>

### a. 多批次相对母本排序（Multi-batch parent-anchored ListMLE）

不同批次实验的反应条件和测试指标不同。框架不强行跨批次对齐绝对读数，而是按 `batch_id` 在**同一批次内部排先后**：

- **母本归零作为参照基准**：将每一批实验对应的起始母本（野生型 `WT` 或上一轮选出的突变底盘）在该批次内的得分固定为 `0`（即 `s(parent) = 0`）。同批次里优于母本的突变体得分自然大于 `0`，劣于母本的小于 `0`。
- **不同测试指标统一转成高低顺序**：把数值越大越好的峰面积（`value`）、数值越小越好的底物剩余量（`value_low`）、粗筛名次（`rank`）以及可选的手工优劣标注（`better_than`）统一转成批内先后关系。
- **按批内顺序计算排序损失**：训练时每次从同一批次内部采样一条由优到劣排列的样本序列 `(s_1, s_2, ..., s_n)`，使用 `ListMLE` 排序损失优化批内相对名次：

$$
\mathcal{L}_{\text{ListMLE}} = -\sum_{k=1}^{n} \log \frac{\exp(s_k)}{\sum_{j=k}^{n} \exp(s_j)}
$$

### b. 双向突变路径组合打分（Bidirectional path-conditional epistasis）

当要在某个底盘 `P` 上同时引入两个新突变 `(A, B)` 时，仅在原底盘 `P` 上单独评估 `A` 和 `B` 无法看出两者合在一起是否冲突或协同。`run_path_epistasis_design.py` 分别沿着“先 `A` 后 `B`”与“先 `B` 后 `A`”两条路径逐步计算条件增益并取平均：

$$
S_{\text{path}}(A, B \mid P) = \frac{1}{2} \left[ \left(\Delta(A \mid P) + \Delta(B \mid P+A)\right) + \left(\Delta(B \mid P) + \Delta(A \mid P+B)\right) \right]
$$

- **正向路径（`P → P+A → P+A+B`）**：先评估底盘 `P` 引入突变 `A` 的得分变化，再把 `A` 写入序列构造中间态 `P+A`（保持 `3Di` 结构字母不变），在 `P+A` 的序列背景下继续评估引入 `B` 的条件得分变化。
- **反向路径（`P → P+B → P+B+A`）**：调换引入顺序（先 `B` 后 `A`），消除人为指定单一路径带来的顺序偏差。
- **省显存反传机制**：训练阶段自动合并同一 mini-batch 内重复出现的中间态序列，并开启梯度检查点（Gradient Checkpointing）重计算，单张 24G / 48G 显卡即可直接对多步组合突变回传排序梯度。

---

## 四、仓库结构与脚本职责

```text
SaProt-FSFP/
├── step1_structure_to_saprot.py     # 结构预处理：PDB/mmCIF -> AA+3Di JSON、低 pLDDT 掩码与 CSV 校验
├── build_homolog_msa.py             # 同源比对构建：从离线 AF3 JSON 或 MMseqs2 接口提取定长同源 MSA
├── compute_gemme_from_msa.py        # 进化参考分计算：序列去冗余加权 + 位点保守度 -> L x 19 GEMME 表
├── step2_train_and_predict_fsfp.py  # 核心训练引擎：LoRA 评分器、多批次 ListMLE、FOMAML 与多底盘预测
├── run_holdout_benchmark.py         # 独立留出集评测：对比 Zero-Shot / Quick / MTL_noMSA / Full_FSFP
├── run_path_epistasis_design.py     # 组合设计主流程：JSON 配置驱动、双向路径打分、去偏置与引物复用统计
├── run_multi_track_design.py        # 多轨道稳健排板：Full_FSFP + Quick + WT-Guard 三重共识筛选
├── scan_on_scaffold.py              # 单底盘快速扩展：复用已缓存集成权重扫描指定底盘 +1 / +2 组合突变
├── rank_all_sites_19aa.py           # 饱和突变表导出：复用缓存权重快速导出 L x 19 全表、热图矩阵与 Excel
├── examples/                        # 120 aa 纯合成端到端示例数据（不含任何真实序列）
│   ├── toy_wt.fasta                 # 合成 120 aa 野生型序列
│   ├── toy_wt_prepared.json         # 合成 AA+3Di 编码、pLDDT 与 Cα 三维坐标
│   ├── toy_msa.fasta                # 合成同源多序列比对（61 条等长序列）
│   ├── toy_gemme.csv                # 合成 120 x 19 = 2,280 条单突变进化参考分
│   ├── toy_aux_dms/                 # 2 个合成近源蛋白 DMS 辅助任务
│   ├── toy_multibatch_assays.csv    # 覆盖 value / rank / value_low 四批次的 36 条合成湿实验记录
│   ├── toy_holdout.csv              # 与训练集无重叠的 9 条独立留出测试数据
│   └── demo_config.json             # 多底盘组合设计与路径打分示例配置文件
└── requirements.txt                 # Python 依赖列表
```

| 使用场景 | 推荐入口脚本 | 主要产出 |
|---|---|---|
| 首次处理新蛋白结构并核对实验表 | `step1_structure_to_saprot.py` | `prepared_wt.json`（含 `sa_seq`、`plddt`、`ca_coords`） |
| 检索同源序列并生成进化参考分 | `build_homolog_msa.py` → `compute_gemme_from_msa.py` | 定长 `MSA` 文件与 `L × 19` `GEMME` 得分 CSV |
| 在独立实验批次上检验模型排序准不准 | `run_holdout_benchmark.py` | 四组方案在留出集上的 `Spearman ρ` / `Pairwise Acc` / `NDCG` |
| **生成下一轮多底盘湿实验候选名单** | `run_path_epistasis_design.py` | 去偏置单步榜、双向路径双步榜、跨底盘共享引物总表与缓存权重 |
| 查看任意底盘全蛋白 `L × 19` 替换预测表 | `rank_all_sites_19aa.py` | 按位点汇总表、全蛋白总榜、`L × 20` 热图矩阵与多页签 `.xlsx` |
| 加上野生型背景约束（`WT-Guard`）做稳健筛选 | `run_multi_track_design.py` | `0.4 Full + 0.4 Quick + 0.2 WT-Guard` 多轨道综合候选表 |

---

## 五、输入数据规范（多批次 CSV 与 JSON 配置）

### 1. 多批次湿实验数据表（CSV）

所有训练与评测脚本统一读取同一格式的 CSV（完整示例见 [`examples/toy_multibatch_assays.csv`](examples/toy_multibatch_assays.csv)）：

| 列名 | 是否必填 | 含义说明 | 示例值 |
|---|---|---|---|
| `batch_id` | 必填 | 实验批次编号；排序损失仅在相同 `batch_id` 内部计算 | `batch1_wt`、`batch4_substrate_left` |
| `parent` | 必填 | 该批次实验共同的起始母本（`WT` 或已有突变底盘） | `WT`、`F18L:L35V`、`R52W` |
| `mutant` | 必填 | 相对于野生型（从 1 开始编号）的完整突变名，多位点用 `:` 分隔 | `F18H`、`F18L:L35V:R52W`、`WT` |
| `metric_type` | 必填 | `value`（越大越好）/ `value_low`（越小越好）/ `rank`（1 最好）/ `none`（仅用 `better_than`） | `value`、`value_low`、`rank` |
| `raw_score` | 条件必填 | 实测数值或名次；未合成出来或测试异常的废点请在数据清洗时直接剔除 | `6.3`、`1.1`、`1` |
| `better_than` | 可选 | 用分号分隔的同批次较差突变名，用于补充无具体读数时的局部优劣对比 | `F64S:D102T;WT` |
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

`run_path_epistasis_design.py` 支持通过单个 JSON 文件管理数据路径、目标底盘和过滤阈值（示例见 [`examples/demo_config.json`](examples/demo_config.json)）：

- `scaffolds`：本轮准备并行推进的起始突变底盘列表（如 `["F18L:L35V", "R52W"]`）。
- `protected_positions`：从 1 开始编号的催化活性中心或关键结合位点，全程禁止修改。
- `partner_mutations` / `hotspot_positions`：用于双向路径组合扫描的优选单点池与重点关注位置。
- `min_ca_dist` / `min_plddt`：最小空间 `Cα` 安全距离（默认 `5.0 Å`）与最低局部结构置信度（默认 `80.0`）。
- `shortlist_per_track`：每个底盘最终保留的候选突变个数。

---

## 六、快速开始（120 aa 合成示例复现）

### 1. 环境准备

建议使用 Python 3.10+ 与支持 `bfloat16` 的 CUDA GPU（首次运行会自动从 HuggingFace 下载 [`westlake-repl/SaProt_650M_PDB`](https://huggingface.co/westlake-repl/SaProt_650M_PDB) 权重；国内网络环境可提前设置 `export HF_ENDPOINT=https://hf-mirror.com`）：

```bash
pip install -r requirements.txt
```

### 2. 从同源 MSA 计算 GEMME 进化参考分

```bash
python compute_gemme_from_msa.py \
  --msa_fasta examples/toy_msa.fasta \
  --out_csv examples/toy_gemme.csv \
  --eval_csv examples/toy_multibatch_assays.csv \
  --eval_batch batch1_wt
```

### 3. 独立留出集测试（对比四组模型方案）

将 `examples/toy_holdout.csv` 完全留作盲测集（不参与任何训练和步数选择），对比 `Zero-Shot`、`Quick`（直接微调）、`MTL_noMSA`（仅近源 DMS 预热）与 `Full_FSFP`（`DMS + MSA + GEMME` 完整流程）：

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

### 4. 多底盘组合突变设计与引物统计

运行主设计脚本，训练双分支 5 种子集成模型（权重自动缓存在 `outputs_path_epistasis_demo/cached_models/`），输出各底盘去偏置候选名单与跨底盘共享引物清单：

```bash
python run_path_epistasis_design.py \
  --config examples/demo_config.json \
  --out_dir outputs_path_epistasis_demo
```

### 5. 导出全蛋白 `L × 19` 饱和突变预测表与热图

直接复用上一步保存的模型权重（无需重新训练），对一个或多个底盘做全序列 `19` 种氨基酸替换扫描，在终端打印目标氨基酸偏移检查表，并导出 `L × 20` 热图矩阵与汇总 Excel：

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

### 6. 可选流程：多轨道 `WT-Guard` 筛选与单底盘追加扫描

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

# 在已有模型上单独对某一新底盘扫描 +1 / +2 组合突变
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

将本工具用于新的目标蛋白时，按以下四步准备输入即可：

1. **提取结构 `3Di` 序列与三维坐标**（需预装 `foldseek`，可通过 `conda install -c conda-forge -c bioconda foldseek` 安装）：
   ```bash
   python step1_structure_to_saprot.py \
     --pdb your_af3_model.cif \
     --ref_fasta your_wt.fasta \
     --csv your_multibatch_assays.csv \
     --plddt_thresh 70.0 \
     --out prepared_wt.json
   ```
   脚本会自动核对结构残基序列与参考 `FASTA` 是否逐位一致，并检查湿实验 CSV 里的野生型字母和位点编号是否正确。

2. **准备同源 MSA 并计算进化参考分**：
   ```bash
   # 方式 A：直接从 AlphaFold 3 输出的 data.json 离线提取同源比对
   python build_homolog_msa.py --wt_json prepared_wt.json --af3_json your_af3_data.json --out target_msa.fasta

   # 方式 B：联网调用 ColabFold MMseqs2 接口检索同源序列
   python build_homolog_msa.py --wt_json prepared_wt.json --out target_msa.fasta

   # 计算 L x 19 GEMME 进化参考分
   python compute_gemme_from_msa.py --msa_fasta target_msa.fasta --out_csv gemme_scores.csv
   ```

3. **（可选）添加近源蛋白 DMS 辅助数据**：若 [ProteinGym](https://proteingym.org/) 或公开文献中有同家族蛋白的深度突变扫描表，可整理成含 `mutant, DMS_score, wt_seq, sa_seq` 四列的 CSV 放入同一文件夹，通过 `--aux_dms_dir` 传入参与 `FOMAML` 预训练；若暂无近源 DMS 数据，仅传 `--msa_fasta` 与 `--gemme_csv` 即可正常运行。

4. **先做留出集验证，再出下一轮实验名单**：建议先留出一批近期独立实验作为 `--holdout_csv` 运行 `run_holdout_benchmark.py`，确认微调后的排序表现优于 `Zero-Shot` 基线后，再复制 [`examples/demo_config.json`](examples/demo_config.json) 填入自有底盘、保护位点与计划合成孔数，运行 `run_path_epistasis_design.py` 与 `rank_all_sites_19aa.py`。

---

## 致谢与参考

- 结构感知蛋白质语言模型底座：[SaProt: Protein Language Modeling with Structure-aware Vocabulary](https://github.com/westlake-repl/SaProt)（Su et al., *ICLR 2024*）
- 小样本蛋白质适应度元学习与排序微调思路：FSFP（*Few-Shot Fitness Prediction*, *Nature Communications 2024*）
- 同源进化保守度打分思想：GEMME（Laine et al., *Molecular Biology and Evolution 2019*）

## License

本项目采用 [MIT License](LICENSE) 开源许可。
