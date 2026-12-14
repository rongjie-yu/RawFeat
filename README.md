# RawFeat：低照度 Raw 特征提取器

RawFeat 以低照度相机的四通道 Bayer Raw 数据为输入，同时输出关键点和 128 维描述子。项目采用**合成 Raw 数据路线**：先把普通 RGB 图像转换成符合相机数值域的带噪 Raw，再训练网络适应低照度噪声。它面向这样的场景：图像很暗、噪声很强，但后续任务仍需要稳定的匹配和几何估计。

训练阶段使用冻结的官方 SuperPoint 作为教师，蒸馏其关键点检测分布；同时利用几何对应训练描述子，并增加灰度恢复分支，引导共享骨干学习部分降噪能力。部署时融合 RepVGG 多分支并删除灰度分支，因此推理阶段只保留检测和描述子两条路径。

当前版本是 **v4**（`configs/formal_v4.yaml`）。v4 在 v3（Brooks Unprocessing + Canon ELD + `USAC_MAGSAC`）基础上，系统解决了合成训练域与真实低光 HDR 部署域的对齐问题：修复 ELD 黑电平减法顺序偏差（`eld_black_level_fix=true`）并采用同曝光 SNR 解耦训练（`ratio_tie_prob=1.0`）配合零 `ratio` 确定性前端契约 **`Contract V1`**（`rawfeat/contract.py`，`weights/v4/contract_v1.json`）；结构上引入面向检测与描述子的双头可重参数化 Stage 2→Stage 3 跨层连接（`s2_skip_mode="dual"`，部署融合为单个 `1×1 Conv`，零残留 BN）；数据侧新增物理 Moffat HDR 炫光合成、过曝眩光核监督掩码（`hdr_prob=0.30, hdr_glare_cap=2.5`）、与部署一致的学生侧 `k=0.35` 软膝压缩及绿通道锚定宽域白平衡随机化（`wb_random_prob=0.35`, `wb_B ∈ [1.1, 4.0]`）。首选权重为 [step 100000](weights/v4/checkpoint_step_100000.pt)（附融合无 gray 部署版 [deployment_step_100000.pt](weights/v4/deployment_step_100000.pt) 与 [deployment_step_100000.onnx](weights/v4/deployment_step_100000.onnx)，并同步归档 `100k_bnrecal` 参照版；`632,161` 参数，RTX 5090 单图前向中位 `0.888 ms` @ `480×640`、`2.085 ms` @ `1104×1600`）。在生产推理口径（`Contract V1` + `threshold=0.0005` + `max_points=1024` + `Lowe's ratio=0.9` + `USAC_MAGSAC@5`）下，RawFeat v4 在 4 大基准上全面显著超越 v3-100k：**COCO-V4N-HDR 66.67%**（**+3.86 pp**，Clean 88.46%）、**COCO-V4N-HighWB 72.43%**（**+3.68 pp**，Clean 89.27%）、**COCO-V4N-sym 73.79%**（**+2.25 pp**，Clean 89.23%）、**完整 116-seq HPatches-V4N 64.52%**（**+1.61 pp**，Clean 72.24%，Viewpoint +1.86 pp / Illumination +1.35 pp）。详见 [v4 权重说明](weights/v4/README.md)、[v4 完整报告](docs/formal_v4_training_and_evaluation_report_20261213.md)、[v4 结果快照](docs/results/v4/) 与 [v4 HPatches 结果](docs/results/hpatches_v4/)。

历史版本 **v3**（`configs/formal_v3.yaml`）首选权重为 [step 100000_bnrecal](weights/v3/checkpoint_step_100000_bnrecal.pt)（附部署版 [deployment_step_100000_bnrecal.pt](weights/v3/deployment_step_100000_bnrecal.pt) 与 [deployment_step_100000_bnrecal.onnx](weights/v3/deployment_step_100000_bnrecal.onnx)），在原线性口径 `USAC_MAGSAC@5` 下 HPatches 五档含噪均值 **62.27%**（Viewpoint Clean 66.23% 首次超越 SuperPoint）、COCO 验证集 **81.50%**（`step 70k` 82.15%），详见 [v3 权重说明](weights/v3/README.md)、[v3 完整报告](docs/formal_v3_training_and_evaluation_report_20261204.md) 与 [v3 结果快照](docs/results/v3/)。

历史版本 **v2**（Unprocessing 版）首选权重为 [step 76000](weights/v2/checkpoint_step_076000.pt)（附部署版 [deployment_step_076000.pt](weights/v2/deployment_step_076000.pt) 与 [deployment_step_076000.onnx](weights/v2/deployment_step_076000.onnx)），旧 RANSAC 口径下 COCO 五档含噪 H-AUC@5 为 **68.8401%** vs MeanAD+SuperPoint **65.0769%**（+3.7632 pp），详见 [v2 权重说明](weights/v2/README.md) 与 [v2 结果快照](docs/results/v2/)。

历史版本 **v1**（InvISP 版）首选权重为 [step 96000](weights/v1/checkpoint_step_096000.pt)，COCO 五档含噪 H-AUC@5 为 **68.0846%** vs MeanAD+SuperPoint **65.6030%**（+2.4816 pp），详见 [v1 权重说明](weights/v1/README.md) 与 [v1 训练分析](docs/formal_training_analysis_20261007.md)。

## 0. 项目做什么

项目使用合成 Raw 数据路线：整个系统先把一张普通 RGB 图像转换成带相机噪声的 Raw Bayer 输入，再训练 RawFeat 学习三件事：

1. 哪些像素附近像关键点，以及关键点在一个 8×8 cell 中的精确位置；
2. 同一个场景在两张图中的局部描述子应该相似；
3. 共享特征中的低层信息应该能够恢复干净灰度。

当前算法、训练边界和数值域以 [唯一设计文档](docs/low_light_raw_feature_extractor_design.md) 为准。历史实验只作为证据，不是可切换的第二套算法。

## 1. 数据如何合成

### 1.1 从普通 RGB 到合成 Raw

训练使用 COCO train2017 图像。每次先从一张源图缩放并裁出一个 480×640 的 RGB crop，再从这个 crop 生成一对有共同内容的视角。代码中的顺序如下：

1. 对同一个 crop 独立调用两次外观增强，得到视角 A 和视角 B。增强函数会从亮度、对比度、Gamma、饱和度、阴影、Gaussian/Motion blur 等候选中独立抽样；这些变换不会在每次采样中全部串联应用。
2. 采样一个随机仿射加轻微透视的单应矩阵 `H`，并检查两侧有效区域覆盖率至少为 50%。视角 A 使用 identity，视角 B 使用 `H`。
3. 将两个外观视角通过纯 PyTorch **Brooks Unprocessing（CVPR 2019）** 管线（`inverse_smoothstep → gamma 2.2 → Canon EOS 5D4 D65 CCM → safe_invert_gains`）转换为连续的三通道线性 sensor RGB（训练期视角 A/B 共享随机 `rgb_gain`，验证固定 `rgb_gain=1.0`）。`H` 在这一步已经生成，但还没有作用到马赛克数据。
4. 在 `_finish_base` 中把 `H` 应用于视角 B 的连续 sRGB 和连续 sensor RGB；视角 A 保持不变。因此，几何变换作用于连续 sensor RGB，且发生在 Bayer 采样之前，不会直接作用于已经采样的马赛克数据。
5. 对变换后的 sensor RGB 采样 RGGB Bayer，得到两张干净 Bayer 图；再对两侧独立采样 ELD 噪声，最后减黑电平、按白电平归一化、应用固定白平衡，按 `[R,G1,G2,B]` 打包成两份 4×240×320 输入。

噪声使用完整的相机 DN 物理域。黑电平为 2048，白电平为 16383，噪声模型可概括为：

$$
x_{noisy}=r\left[\frac{x_{clean}}{r}+n_{ELD}\left(\frac{x_{clean}}{r}\right)\right].
$$

这里的 `x_clean` 是干净 sensor DN，`x_noisy` 是加入噪声后的 sensor DN，`r` 是曝光比，`n_ELD` 是 Canon EOS 5D Mark IV ELD 标定产生的综合噪声。每个视角独立采样噪声；训练课程从 `r=1` 开始，逐渐扩展到 `r=100`。`r=1` 仍然有 ELD 噪声，并不等于干净图。

### 1.2 标签从哪里来

标签全部来自同一对干净视角，因此不需要人工逐点标注。

**关键点标签。** 冻结官方 MagicLeap SuperPoint，在几何变换后的干净 sRGB 灰度图上运行。它在每个 8×8 cell 输出 65 类概率：前 64 类表示 cell 内的 64 个像素位置，最后一类是 dustbin（表示该 cell 没有关键点）。RawFeat 学习这个完整分布，而不是只学习一个二值角点图。

**clean gray 标签。** 在 Bayer 采样之前，从干净 sensor RGB 减黑电平、归一化并应用同一白平衡，再按 `0.299R+0.587G+0.114B` 得到全分辨率灰度目标。这个目标保留外观变化，只约束传感器域的恢复能力。

两条监督分支都从同一对干净视角产生：SuperPoint 产生关键点概率分布，干净 sensor RGB 产生 clean gray。

![RawFeat 合成数据与监督标签流程](docs/figures/data_synthesis_pipeline.png)

图 1：用真实 COCO 样本按代码顺序展示 crop、独立外观、`H`、InvISP、连续几何变换、Bayer、ELD 噪声和 packed Raw；下方是从同一干净视角并行得到的关键点概率、clean gray 和几何对应坐标。

## 2. 网络结构

输入是四通道打包 Bayer，网络不需要先把 Raw 还原成普通 RGB。共享骨干和三个输出分支如下：

| 模块 | 输出尺寸（相对原图） | 通道/输出 | 作用 |
|---|---:|---:|---|
| 输入 | H/2 × W/2 | 4 | `[R,G1,G2,B]` 打包 Raw |
| S1 | H/2 × W/2 | 24，2 个 RepVGG block | 保留低层纹理和噪声信息 |
| S2 | H/4 × W/4 | 48，3 个 RepVGG block | 下采样并扩大感受野 |
| S3 | H/8 × W/8 | 96，4 个 RepVGG block | 提供检测和描述子所需的高层特征 |
| 检测头 | H/8 × W/8 | 65 logits | 64 个 cell 内位置 + dustbin |
| 描述子头 | H/8 × W/8 | 128 通道 | 生成 128 维描述子网格 |
| gray 头 | H × W | 1 通道 | 训练时的降噪辅助输出 |

每个 RepVGG block 在训练时是 `3×3 Conv+BN`、`1×1 Conv+BN` 和可用的 `Identity+BN` 相加后接 ReLU。部署时用 BN 统计量把这些分支代数融合成一个带偏置的 3×3 卷积，输出数值保持一致。

检测头的 65 类 logits 通过 pixel shuffle 还原为全分辨率 score map，再做阈值、NMS、边界过滤和最多 1024 点的选点。描述子头输出 128 通道网格，先做 L2 归一化，再在关键点坐标处双线性采样。

gray 分支从 S2 用 1×1 卷积降到 24 通道，上采样到 S1 的尺寸，与 S1 拼接后经过 `3×3 + ReLU` 和 `1×1` 得到 4 个半分辨率通道，最后 pixel shuffle×2 得到全分辨率灰度。它直接给 S1/S2 梯度，S3 不接收 gray 的梯度；部署导出时整个分支被删除。

![RawFeat 网络结构与部署裁剪](docs/figures/rawfeat_architecture.png)

图 2：共享骨干、检测头、描述子头和训练期 gray 分支；底部说明部署时融合 RepVGG 分支并删除 gray 分支。

## 3. Loss 函数

总损失有三部分：检测、匹配和 gray。冻结的 SuperPoint 只提供检测目标，RawFeat 是训练对象；梯度不会回到 SuperPoint。

### 3.1 检测损失：同时学“有没有”和“在哪里”

检测头对每个 8×8 cell 输出 65 个 logits，经过 softmax 后得到概率。记 `c` 为 cell 编号，`i=0,...,63` 为 cell 内的 64 个位置，`P_T(c,i)` 为 SuperPoint 的概率，`P_R(c,i)` 为 RawFeat 的概率。第 64 类是 dustbin。

先把前 64 个位置的概率加起来，得到这个 cell“有关键点”的质量：

$$
m_{T,c}=\sum_{i=0}^{63}P_T(c,i),\qquad
m_{R,c}=\sum_{i=0}^{63}P_R(c,i).
$$

在有关键点的条件下，cell 内的位置分布为：

$$
q_{T,c,i}=\frac{P_T(c,i)}{m_{T,c}},\qquad
q_{R,c,i}=\frac{P_R(c,i)}{m_{R,c}}.
$$

当教师质量 `m_{T,c}` 较小时，位置项会被自动降权；背景 cell 的位置分布对损失贡献很小。实现中采用稳定的对数计算，使位置项在背景处的贡献趋近于零。

`KL(P\|Q)` 是 KL 散度（衡量两个概率分布差异的数值）；公式中的 `x` 表示概率分布的类别：

$$
\mathrm{KL}(P\|Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}.
$$

`Bern(p)` 是 Bernoulli 分布（只有两个结果的分布）：这里两个结果是“有关键点”，概率为 `p`，以及“没有关键点”，概率为 `1-p`。因此检测损失拆成：

$$
L_{occ}=\frac{1}{N}\sum_c v_c\,\mathrm{KL}\left(\mathrm{Bern}(m_{T,c})\,\|\,\mathrm{Bern}(m_{R,c})\right),
$$

$$
L_{pos}=\frac{1}{\max(M,1)}\sum_c v_c m_{T,c}\,\mathrm{KL}(q_{T,c}\|q_{R,c}),
$$

$$
L_{det}=L_{occ}+L_{pos}.
$$

这里 `v_c` 是有效 cell 掩码（有效为 1，无效为 0），`N=Σ_c v_c` 是有效 cell 数，`M=Σ_c v_c m_{T,c}` 是有效 cell 上教师关键点总质量。`L_occ` 学“这一格有没有点”，`L_pos` 学“点在这一格的哪个位置”。按 `M` 归一化后，少量真实关键点的定位误差不会被大量背景格子淹没。

### 3.2 匹配损失：两张图中的对应描述子要相似

对应坐标由数据合成时的 `H` 和有效区域掩码在线计算。对第 `i` 个 A 视角点和第 `j` 个 B 视角点，在描述子网格上做双线性采样并 L2 归一化，得到 128 维单位向量 `a_i` 和 `b_j`。若一对样本有 `N` 个有效对应点，温度参数为 `τ=0.1`，相似度矩阵为：

$$
S_{ij}=\frac{a_i^{\mathsf T}b_j}{\tau},\qquad \tau=0.1.
$$

`a_i^{\mathsf T}b_j` 是两个描述子的点积，单位向量下等于余弦相似度。对 `S` 的每一行做 softmax（指数后归一化，使一行变成概率），表示“一个 A 点在所有 B 点中选谁”；对每一列做 softmax，表示反方向的选择。匹配损失是两个方向交叉熵（正确项的负对数概率）的平均：

$$
L_{match}=-\frac{1}{2N}\sum_{i=1}^{N}
\left[\log\mathrm{softmax}_{row}(S)_{ii}
+\log\mathrm{softmax}_{col}(S)_{ii}\right].
$$

第 `i` 个 A 视角点与第 `i` 个 B 视角点由 `H` 确定为对应点。行方向避免一个点对应多个候选，列方向避免多个点挤到同一个候选。

### 3.3 gray 损失：让共享低层特征学会恢复暗部

gray 分支预测全分辨率灰度 `\hat Y`，目标是 clean sensor RGB 经过黑电平、白平衡和灰度转换得到的 `Y`。低亮度像素更容易受噪声影响，因此采用带亮度权重的 MSE：

$$
w_p=(Y_p+\epsilon)^{-2},\qquad \epsilon=0.01,
$$

$$
L_{gray}=\frac{\sum_p v_p w_p(\hat Y_p-Y_p)^2}
{\sum_p v_p w_p}.
$$

这里 `p` 是像素编号，`Y_p` 是 clean gray 目标，`\hat Y_p` 是 gray 分支输出，`v_p` 是有效像素掩码，`w_p` 是根据目标亮度计算的权重，`\epsilon` 防止极暗像素的权重无限增大。gray 分支的作用是给共享的 S1/S2 特征提供降噪方向；gray loss 下降本身不等于检测质量一定提高。

训练时的总损失为：

$$
L=L_{det}+\lambda_m L_{match}+10L_{gray}.
$$

`λ_m` 是匹配损失系数：阶段 A 为 0，阶段 B 从 0 线性增加到 1，阶段 C 固定为 1。`10` 是 v1 的 gray 工程权重，当前没有声称它已经被单独标定为最优值。阶段 A 不计算匹配项，日志中记为“未计算”，而不是把未计算伪装成数值 0。

## 4. 训练策略

### 4.1 分阶段训练

分阶段的目的，是先让共享特征和检测头建立可用响应，再让描述子逐步接入，减少多个任务在训练初期互相干扰。

| 阶段 | 更新范围 | 训练内容 |
|---|---:|---|
| A：检测 + 降噪 | 1–50000 | `L_det + 10L_gray`；描述子头冻结，不做匹配前向 |
| B：匹配接入 | 50001–55000 | 检测和 gray 持续训练，`λ_m` 从 0 线性升到 1 |
| C：联合细化 | 55001–100000 | 检测、匹配、gray 同时训练，`λ_m=1` |

这是 v1 的选定路线；有限对照没有证明它一定优于同预算持续联合，因此本文档仅描述实际采用的训练方案，不把阶段比例说成理论最优。

### 4.2 噪声课程和优化器

- `r_max` 在前 5000 步为 1，从第 5000 步到第 40000 步按余弦曲线扩展到 100；每个视角从 `[1,r_max]` 对数均匀采样。
- 每个 optimizer update 处理 4 个图像对，并累积 4 个 microbatch，即有效 16 对；使用 FP32、正常 BatchNorm、AdamW 和全局梯度裁剪 5。
- 学习率从 `3e-6` 在前 2000 步线性升到 `3e-4`，保持到 50000 步；之后余弦下降到 `3e-6`。
- 随机种子为 42。数据请求由绝对 sample cursor 决定，暂停和恢复不会重复样本或重新开始阶段。
- 每 1000 步保存 checkpoint，每 2000 步进行固定验证；同时记录 loss、实际 ratio、匹配系数、梯度裁剪、显存和耗时。阶段边界 50000、55000、100000 会单独保存和分析。

## 5. HPatches 评估方式

### 5.1 数据和条件

评估使用 HPatches **完整图像序列**，不是只在已知关键点 patch 上测描述子。协议包含 116 个序列（57 个 illumination、59 个 viewpoint）、696 张图和官方 `1→2、1→3、1→4、1→5、1→6` 共 580 对。

两张原始 RGB 图分别经过当前 InvISP→sensor RGB→RGGB Bayer→ELD 流程，保持真实光照/视角差异。每张图先按比例缩放并中心裁成 640×480，同时更新单应矩阵；两种方法读取同一份固定 noisy Bayer cache。

正式条件为：

| 条件 | 参考图 | 目标图 | 含义 |
|---|---:|---:|---|
| clean | clean | clean | 关闭 ELD |
| ratio1 | 1 | 1 | 最低档 ELD 噪声 |
| ratio4/16/64/100 | r | r | 两侧相同档位、噪声实例独立 |

本协议只含对称 `(r,r)`，不把 `(1,r)` 或 `(r,1)` 混入主分数。五个含噪档等权平均，clean 单独报告。

### 5.2 两种方法和匹配流程

- **RawFeat**：使用部署版 RawFeat，输入 4 通道 packed Bayer；gray 分支已删除，RepVGG 已融合。
- **SuperPoint**：使用官方 SuperPoint 权重；输入来自同一 noisy Bayer，但沿用当前 MeanAD 预处理后再送入 SuperPoint。这里的 MeanAD+SuperPoint 是统一的对照方法，不新增其他 MeanAD 组合。

两种方法都使用阈值 0.005、NMS 半径 4、border 8、最多 1024 点、互为最近邻（MNN）匹配和 RANSAC。RANSAC 重投影阈值为 3 px，confidence=0.999，最多 10000 次迭代，随机种子固定。

每张图必须单独推理（`batch_size=1`），记录网络前向、特征解码、完整单图耗时和峰值显存。一次评估会同时生成逐对结果、预设样例的六档可视化、延迟统计以及 Markdown、HTML 和 CSV 报告。

### 5.3 指标怎么读

先用 MNN 匹配估计单应矩阵，再比较估计矩阵和真实矩阵投影四个角点的平均误差 `e`。对阈值 `T`，本项目的 H-AUC@T 是：

$$
\mathrm{H\!-\!AUC}@T
=\frac{1}{K}\sum_{k=1}^{K}
\max\left(0,1-\frac{e_k}{T}\right).
$$

`K` 是评估图像对的数量，`e_k` 是第 `k` 对图像四个角点的平均投影误差，`T` 是误差阈值（例如 1、3、5 像素）。每对图像的贡献被限制在 0 到 1：误差为 0 时贡献为 1，误差达到或超过 `T` 时贡献为 0。因此 H-AUC@5 越高表示几何估计越准；它不是关键点检测召回率，也不是“5 像素以内的样本比例”。报告同时给出 `success≤5`、匹配精度、重复性、检测点数和失败数，避免只看一个分数。

## 6. v4、v3、v2 与 v1 评估结果

### 6.0 v4 评估结果（`Contract V1` + `deploy`，`USAC_MAGSAC`）

完整训练、消融与成对 Bootstrap 审计见 [v4 完整报告](docs/formal_v4_training_and_evaluation_report_20261213.md)，证据归档于 [docs/results/v4](docs/results/v4/) 与 [docs/results/hpatches_v4](docs/results/hpatches_v4/)。全部评估在统一部署前端 **`Contract V1`**（[contract_v1.json](weights/v4/contract_v1.json)，单图因果增益锁定 + `k=0.35` 高光软膝，零外部 `ratio` 参数）与生产选点/匹配协议 **`deploy`**（`threshold=0.0005`、`max_points=1024`、`subpixel="none"`、MNN + `Lowe's ratio=0.9`、`USAC_MAGSAC@5`）下执行。

#### v4 HPatches-V4N 合成 Raw 评估结果（116 序列 / 580 对 / 单图 FP32，`deploy`）

| 分组 / 模型 | 五档含噪均值 (`M@5`) | Clean (`M@5`) | `M@1` | 匹配精度 | 1× / 4× / 16× / 64× / 100× |
|---|---:|---:|---:|---:|---|
| **ALL** — **RawFeat v4 (`step 100k`, 首选)** | **64.52%** | 72.24% | 16.23% | 62.0% | 71.9 / 71.7 / 67.3 / 58.2 / 53.6 |
| **ALL** — RawFeat v4 (`100k_bnrecal`) | 64.38% | **72.51%** | **16.40%** | **62.3%** | 71.9 / 70.9 / 67.4 / 58.4 / 53.4 |
| **ALL** — RawFeat v3 (`100k_bnrecal`) | 62.91% | 70.59% | 15.53% | 61.7% | 70.7 / 69.1 / 65.0 / 56.9 / 52.9 |
| **Viewpoint** — **RawFeat v4 (`step 100k`, 首选)** | **59.65%** | 65.53% | 14.52% | 63.1% | 65.2 / 65.9 / 61.8 / 53.8 / 51.6 |
| **Viewpoint** — RawFeat v4 (`100k_bnrecal`) | 59.49% | **66.03%** | **14.58%** | **63.3%** | 64.9 / 64.2 / 61.8 / 54.3 / 52.3 |
| **Viewpoint** — RawFeat v3 (`100k_bnrecal`) | 57.79% | 63.55% | 13.42% | 62.7% | 63.7 / 62.9 / 59.2 / 52.7 / 50.4 |
| **Illumination** — **RawFeat v4 (`step 100k`, 首选)** | **69.57%** | 79.19% | 18.00% | 60.9% | 78.7 / 77.7 / 73.0 / 62.7 / 55.7 |
| **Illumination** — RawFeat v4 (`100k_bnrecal`) | 69.44% | **79.22%** | **18.28%** | **61.2%** | 79.1 / 77.8 / 73.2 / 62.6 / 54.5 |
| **Illumination** — RawFeat v3 (`100k_bnrecal`) | 68.22% | 77.88% | 17.72% | 60.6% | 77.8 / 75.5 / 71.1 / 61.2 / 55.5 |

#### v4 COCO-V4N 三大基准评估结果（256 源 / 1536 对 / `Contract V1` + `deploy`）

| 基准 | RawFeat v4 (`step 100k`, 首选) | RawFeat v4 (`100k_bnrecal`) | RawFeat v3 (`100k_bnrecal`) | `v4(100k) − v3` (95% CI) | Clean (`v4 / v3`) |
|---|---:|---:|---:|---:|---:|
| **COCO-V4N-HDR**（高光炫光） | **66.67%** | **66.71%** | 62.80% | **+3.86 pp** `[+2.85, +4.89]` | **88.46%** / 85.44% |
| **COCO-V4N-HighWB**（宽域高蓝增益） | **72.43%** | 71.67% | 68.74% | **+3.68 pp** `[+2.87, +4.51]` | **89.27%** / 87.13% |
| **COCO-V4N-sym**（对称低光基准） | **73.79%** | 73.38% | 71.54% | **+2.25 pp** `[+1.45, +3.04]` | **89.23%** / 87.25% |

跨三协议（`deploy` / `top1024` / `default`）全 12 个评测格中，首选权重 [step 100000](weights/v4/checkpoint_step_100000.pt) 较 v3-100k 全胜（`+0.97` 至 `+4.57 pp`），且相对 `100k_bnrecal` 10 胜 2 平（在 `COCO-V4N-HighWB` 上领先 `+0.76 pp [+0.20, +1.33]`，因收敛的 `bn_momentum=0.01` EMA 统计避免了重尾高 WB 批次上的浅层方差膨胀）。

融合部署版 [deployment_step_100000.pt](weights/v4/deployment_step_100000.pt)（11/11 RepVGG 融合 + 2/2 S2 跨层融合、无 gray 分支、零残留 BN、632,161 参数、4.21G MACs @ `480×640` / 24.21G MACs @ `1104×1600`）在 RTX 5090 上单图前向中位延迟为 **0.888 ms**（`[1,4,240,320]`）与 **2.085 ms**（`[1,4,552,800]`，仅较 v3 增加 `0.13 ms`），同步导出通过动态尺寸与 ONNX Runtime 校验（`max_abs ≤ 1.38e-5`）的 [deployment_step_100000.onnx](weights/v4/deployment_step_100000.onnx)。

### 6.1 v3 评估结果（`USAC_MAGSAC`，Unprocessing + ELD）

完整训练与消融分析见 [v3 完整报告](docs/formal_v3_training_and_evaluation_report_20261204.md)，证据归档于 [docs/results/v3](docs/results/v3/) 与 [docs/results/hpatches_v3](docs/results/hpatches_v3/)。

#### v3 HPatches 合成 Raw 评估结果（116 序列 / 580 对 / 单图 FP32，`USAC_MAGSAC@5`）

| 分组 / 模型 | 五档含噪均值 (`M@5`) | Clean (`M@5`) | `M@1` | 匹配精度 | 1× / 4× / 16× / 64× / 100× |
|---|---:|---:|---:|---:|---|
| **ALL** — **RawFeat v3 (`100k_bnrecal`)** | **62.27%** | **72.11%** | **13.87%** | **54.4%** | 71.1 / 70.0 / 65.8 / 54.7 / 49.7 |
| **ALL** — RawFeat v2 (`step 76k`) | 60.22% | 70.03% | 12.72% | 52.8% | 69.0 / 66.8 / 63.3 / 54.4 / 47.6 |
| **ALL** — MeanAD+SuperPoint | 57.53% | 72.80% | 13.38% | 52.4% | 71.6 / 69.7 / 62.5 / 45.7 / 38.1 |
| **Viewpoint** — **RawFeat v3 (`100k_bnrecal`)** | **59.36%** | **66.23%** | **13.74%** | **54.8%** | 66.3 / 65.5 / 62.5 / 52.5 / 50.0 |
| **Viewpoint** — RawFeat v2 (`step 76k`) | 56.30% | 63.35% | 11.84% | 52.1% | 62.6 / 60.7 / 59.8 / 50.6 / 47.8 |
| **Viewpoint** — MeanAD+SuperPoint | 54.18% | 65.97% | 12.22% | 51.5% | 65.6 / 65.0 / 59.6 / 42.2 / 38.5 |
| **Illumination** — **RawFeat v3 (`100k_bnrecal`)** | **65.28%** | 78.20% | 14.01% | **54.1%** | 76.1 / 74.6 / 69.2 / 57.1 / 49.4 |
| **Illumination** — RawFeat v2 (`step 76k`) | 64.27% | 76.94% | 13.63% | 53.5% | 75.5 / 73.2 / 66.9 / 58.3 / 47.4 |
| **Illumination** — MeanAD+SuperPoint | 61.00% | **79.88%** | **14.57%** | 53.3% | 77.8 / 74.6 / 65.5 / 49.4 / 37.7 |

#### v3 COCO 固定 Raw 验证结果（256 源 / 1536 对，`USAC_MAGSAC@5`）

| 条件 | RawFeat v3 (`100k_bnrecal`) | RawFeat v3 (`step 70k`) | MeanAD+SuperPoint | `100k_bnrecal`−SP |
|---|---:|---:|---:|---:|
| clean | 92.31% | **92.47%** | 91.59% | +0.72 pp |
| ratio1 | 90.63% | **90.77%** | 89.97% | +0.66 pp |
| ratio4 | 88.81% | **88.94%** | 87.23% | +1.58 pp |
| ratio16 | 83.21% | **84.28%** | 80.06% | +3.15 pp |
| ratio64 | 75.24% | **75.44%** | 63.53% | +11.71 pp |
| ratio100 | 69.60% | **71.30%** | 54.50% | +15.10 pp |
| **五档含噪平均** | **81.50%** | **82.15%** | **75.06%** | **+6.44 pp** |

融合部署版 [deployment_step_100000_bnrecal.pt](weights/v3/deployment_step_100000_bnrecal.pt)（11/11 RepVGG 融合、无 gray 分支、595,105 参数、4.03G MACs）在 RTX 5090 单图 `[1,4,240,320]` 网络前向中位延迟 **0.824 ms**（均值 **0.828 ms**，1,207.5 images/s），并已同步导出通过 ONNX Runtime 与动态尺寸核验的 [deployment_step_100000_bnrecal.onnx](weights/v3/deployment_step_100000_bnrecal.onnx)。

### 6.2 v2 COCO 固定 Raw 验证结果（历史 RANSAC 口径，Unprocessing + ELD，256 源 / 1536 对）

使用 v2 首选权重 [step 76000](weights/v2/checkpoint_step_076000.pt)（协议 `rawfeat.coco.unprocessing.v1`，结果归档于 [docs/results/v2](docs/results/v2/)）：

| 条件 | RawFeat v2 (`step 76k`) | MeanAD+SuperPoint | RawFeat−SuperPoint |
|---|---:|---:|---:|
| clean | 88.6224% | 87.2506% | +1.3718 pp |
| ratio1 | 85.6915% | 84.1819% | +1.5096 pp |
| ratio4 | 81.4488% | 79.1559% | +2.2929 pp |
| ratio16 | 71.7755% | 68.4034% | +3.3721 pp |
| ratio64 | 55.7478% | 50.4410% | +5.3068 pp |
| ratio100 | 49.5369% | 43.2022% | +6.3347 pp |
| **五档含噪平均** | **68.8401%** | **65.0769%** | **+3.7632 pp** |

融合部署版 [deployment_step_076000.pt](weights/v2/deployment_step_076000.pt)（11/11 RepVGG 融合、无 gray 分支、595,105 参数、4.03G MACs）在 RTX 5090 单图 `[1,4,240,320]` 网络前向均值 **1.086 ms**（921 images/s），同期已导出并通过 ONNX Runtime 数值核验的 [deployment_step_076000.onnx](weights/v2/deployment_step_076000.onnx)。

#### v2 HPatches 合成 Raw 评估结果（Unprocessing + ELD，116 序列 / 580 对 / 单图推理）

使用融合部署权重 [deployment_step_076000.pt](weights/v2/deployment_step_076000.pt)，完整结果归档于 [docs/results/hpatches_v2](docs/results/hpatches_v2/report.md)：

| 条件 | RawFeat v2 (`step 76k`) | MeanAD+SuperPoint | RawFeat−SuperPoint |
|---|---:|---:|---:|
| clean | 64.4114% | 66.5973% | −2.1859 pp |
| ratio1 | 63.0608% | 63.6003% | −0.5395 pp |
| ratio4 | 60.2871% | 60.7155% | −0.4284 pp |
| ratio16 | 53.2256% | 51.5094% | +1.7162 pp |
| ratio64 | 38.9280% | 34.9787% | +3.9493 pp |
| ratio100 | 33.1728% | 27.8124% | +5.3604 pp |
| **五档含噪平均** | **49.7349%** | **47.7233%** | **+2.0116 pp** |

按序列做 10000 次 cluster bootstrap：全部序列差值 95% 区间为 **[+0.66, +3.36] pp**（68 胜 / 48 负）；illumination 为 **+2.87 pp** `[+1.05, +4.79]`，viewpoint 为 **+1.18 pp** `[−0.79, +3.20]`。单图前向耗时 **0.970 ms**（SuperPoint 4.601 ms），端到端中位耗时 **4.125 ms**（SuperPoint 33.935 ms），峰值显存 **29.5 MiB**（SuperPoint 160.4 MiB）。

### 6.3 v1 HPatches 合成 Raw 评估结果（历史 InvISP 协议，H-AUC@5）

以下历史结果由 v1 权重 [step 96000](weights/v1/checkpoint_step_096000.pt) 在 InvISP+ELD 合成 Raw HPatches（116 序列 / 580 对 / 单图推理）上完整运行得到，结果快照在 [docs/results/hpatches_v1](docs/results/hpatches_v1/)。

| 条件 | RawFeat | SuperPoint | RawFeat−SuperPoint |
|---|---:|---:|---:|
| clean | 64.1318% | 65.1109% | −0.9791 pp |
| ratio1 | 62.4933% | 62.8340% | −0.3407 pp |
| ratio4 | 58.2324% | 59.0165% | −0.7841 pp |
| ratio16 | 50.9315% | 49.6194% | +1.3121 pp |
| ratio64 | 38.3912% | 35.0381% | +3.3531 pp |
| ratio100 | 33.1051% | 27.9662% | +5.1389 pp |
| **五档含噪平均** | **48.6307%** | **46.8948%** | **+1.7359 pp** |

按序列做 10000 次 cluster bootstrap，全部序列的差值 95% 区间为 **[+0.51, +3.00] pp**；illumination 为 **[+1.27, +4.82] pp**，viewpoint 为 **[−1.15, +2.22] pp**。这说明 v1 在本合成 Raw 协议上整体高于对照，但 viewpoint 子集的差异仍不确定。

### 6.4 单图耗时

下表是六档条件的平均单图结果，包含输入处理、网络前向和特征解码；cache 生成不计入。SuperPoint 行包含其 CPU MeanAD/去马赛克预处理。

| 方法 | 平均耗时/图 | 平均吞吐 | 峰值显存 |
|---|---:|---:|---:|
| RawFeat | 3.802 ms | 263.4 images/s | 29.5 MiB |
| SuperPoint | 30.982 ms | 33.0 images/s | 160.4 MiB |

本次完整评估总墙钟时间为 **608.1 秒**，其中包括 696 张图在六档条件下的两种单图推理、匹配、可视化和报告生成。

### 6.5 典型场景

每张总览图都包含同一场景的 **clean、ratio1、ratio4、ratio16、ratio64、ratio100** 六行；左列是 RawFeat，右列是 SuperPoint。绿色线表示满足 3 px 几何误差的 MNN，红色线表示错误匹配，黄色框/蓝色框分别表示估计和真实单应性投影。图像展示的是合成 Raw 输入，不是原始 sRGB。

**illumination：`i_autannes/3`。** 随噪声增强，RawFeat 和 SuperPoint 的有效匹配都会减少；ratio64/100 时 RawFeat 通常保留更多候选。

![i_autannes/3 六档 RawFeat 与 SuperPoint 对比](docs/results/hpatches_v1/visualizations/rawfeat_hpatches_i_autannes_3_all_conditions.png)

**viewpoint：`v_abstract/2`。** 该场景的几何变化更强，低噪声档两者都能形成大量匹配；ratio64/100 时 SuperPoint 的错误匹配明显增多，RawFeat 的估计结果相对更稳定，但并非每个 viewpoint 样例都由 RawFeat 胜出。

![v_abstract/2 六档 RawFeat 与 SuperPoint 对比](docs/results/hpatches_v1/visualizations/rawfeat_hpatches_v_abstract_2_all_conditions.png)

这个 HPatches 结果是“HPatches 图像经过 InvISP+ELD 后的合成 Raw 评估”，不是官方 RGB HPatches benchmark 分数，也不能直接等同于真实相机拍摄的低照度结果。

## 7. 环境配置

### 7.1 创建 Python 环境

项目按 CUDA 版 PyTorch 运行，训练、数据合成和正式评估都需要 GPU。推荐使用仓库中的环境文件：

```bash
git clone git@github.com:rongjie-yu/RawFeat.git
cd RawFeat
conda env create -f environment.yml
conda activate rawfeat
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
```

如果已有同名环境，可以按 `requirements.txt` 安装依赖。代码默认使用 FP32，并关闭影响复现的 TF32 快路径。

### 7.2 下载并校验官方资产

```bash
bash scripts/fetch_assets.sh
```

脚本固定 SuperPoint 和 ELD 的仓库提交，并校验关键文件的 SHA256。COCO train2017/val2017 需要放在配置中的 `coco_root` 下；HPatches 完整图像序列需要放在：

```text
/homes/rongjie/datasets/hpatches-sequences-release
```

HPatches 数据完整性可先检查：

```bash
python -m rawfeat.cli hpatches-preflight \
  --dataset-root /homes/rongjie/datasets/hpatches-sequences-release \
  --integrity /homes/rongjie/datasets/hpatches-sequences-release/dataset_integrity.json \
  --verify-hashes
```

### 7.3 运行检查

```bash
bash scripts/run_required_checks.sh
```

这条命令只做测试和只读预检，不启动训练。

## 8. 训练步骤

### 8.1 只做短 smoke 检查

`configs/smoke.yaml` 使用同一套模型、loss 和调度，只把总预算压缩到 600 次更新：

```bash
CUDA_VISIBLE_DEVICES=3 python -m rawfeat.cli train \
  --config configs/smoke.yaml \
  --output outputs/smoke
```

smoke 的目的是检查数据、梯度、checkpoint 和恢复，不代表正式训练质量。

### 8.2 启动正式训练与断点续训

正式配置从随机初始化开始，不能把 smoke 或历史短训权重当作正式初始化：

```bash
CUDA_VISIBLE_DEVICES=0 python -m rawfeat.cli preflight --config configs/formal.yaml
CUDA_VISIBLE_DEVICES=0 python -m rawfeat.cli train \
  --config configs/formal.yaml \
  --output outputs/formal_unprocessing_100k
```

训练期间会在输出目录写入 `scalars.jsonl`、TensorBoard、诊断、阶段边界和 `rawfeat.checkpoint.v2` 格式 checkpoint；收到 `SIGINT`/`SIGTERM` 时会在当前步结束后原子保存并优雅退出。续训支持直接 `--resume auto`（自动定位 `<output>/latest.pt`），并允许更换 GPU 卡号与路径：

```bash
CUDA_VISIBLE_DEVICES=0 python -m rawfeat.cli train \
  --config configs/formal.yaml \
  --resume auto \
  --output outputs/formal_unprocessing_100k
```

## 9. 部署与评估步骤

### 9.1 导出部署模型

下面命令把训练 checkpoint 转为融合 RepVGG、删除 gray 分支的部署模型。`--force` 只覆盖同一输出路径的旧导出文件：

```bash
CUDA_VISIBLE_DEVICES=3 python -m rawfeat.cli export \
  --checkpoint weights/v1/checkpoint_step_096000.pt \
  --output outputs/deployment/v1/step096000/deployment.pt \
  --manifest manifests/hpatches_synthetic_raw_v1.json \
  --cache outputs/hpatches_synthetic_raw_v1/cache_full \
  --device cuda:0 --benchmark-repeats 100 --warmup 20 --force
```

导出后可运行 `python -m rawfeat.cli hpatches-deploy-smoke --help` 查看部署模型与未融合模型的一致性检查入口。

如果下游运行时需要 ONNX，可以直接从训练 checkpoint 或上面的 `.pt` 部署文件导出。脚本会再次检查并确保 11 个 RepVGG 块已融合，删除 `gray_reduce`、`gray_conv`、`gray_output`，且 ONNX 只保留 `logits` 与 `descriptors` 两个输出：

```bash
python scripts/export_onnx.py \
  --checkpoint weights/v1/checkpoint_step_096000.pt \
  --output outputs/deployment/v1/step096000/deployment.onnx \
  --input-height 240 --input-width 320 --device cpu --force
```

输入是 `[N,4,H,W]` 的 packed Bayer 张量，`H/W` 为 packed 尺寸并需为 4 的倍数；默认导出 batch、空间维度动态的 FP32 图。输出旁边会写入 `deployment.onnx.metadata.json`，默认使用 ONNX checker 和 ONNX Runtime 对 PyTorch 输出做数值校验。需要固定形状时加 `--static-shape`，没有 ONNX Runtime 时可以加 `--skip-validation` 跳过校验。

### 9.2 生成 HPatches cache

完整 cache 约 4.8GB，按单图保存六档 FP32 Bayer 数据。只需生成一次：

```bash
CUDA_VISIBLE_DEVICES=0 python -m rawfeat.cli hpatches-cache \
  --manifest manifests/hpatches_synthetic_raw_v1.json \
  --cache outputs/hpatches_synthetic_raw_v2/cache_full \
  --eld-calibration third_party/ELD/camera_params/release/CanonEOS5D4_params.npy \
  --device cuda:0
```

### 9.3 一次命令完成完整评估和报告

评估强制单图推理，不能把 `--batch-images` 改成大于 1。一次运行会同时生成 `summary.json`、逐对 JSONL、延迟统计、预设样例的六档可视化以及 Markdown、HTML 和 CSV 报告：

```bash
CUDA_VISIBLE_DEVICES=3 python -m rawfeat.cli hpatches-evaluate \
  --checkpoint outputs/deployment/v1/step096000/deployment.pt \
  --manifest manifests/hpatches_synthetic_raw_v1.json \
  --cache outputs/hpatches_synthetic_raw_v1/cache_full \
  --output outputs/hpatches_synthetic_raw_v1/full_step096000 \
  --superpoint-repo third_party/SuperPointPretrainedNetwork \
  --device cuda:0 --batch-images 1
```

报告入口是：

```text
outputs/hpatches_synthetic_raw_v1/full_step096000/report/report.html
outputs/hpatches_synthetic_raw_v1/full_step096000/report/report.md
```

`hpatches-report` 只用于已有结果的只读重新导出；正常完整评估不需要再执行第二条报告命令。

## 目录速查

| 路径 | 内容 |
|---|---|
| `rawfeat/model.py` | RawFeat 网络、双头 S2→S3 跨层连接与 RepVGG 部署融合 |
| `rawfeat/contract.py` | `Contract V1` 确定性单图/首帧增益与高光软膝输入前端 |
| `rawfeat/onnx_export.py` / `scripts/export_onnx.py` | ONNX 部署导出、图检查和 PyTorch/ONNX Runtime 数值核对 |
| `rawfeat/losses.py` | 检测、匹配、gray 三项 loss |
| `rawfeat/data.py` / `rawfeat/noise.py` / `rawfeat/sensor.py` | COCO 合成 Raw、HDR 炫光、宽域白平衡、ELD 噪声和数值域转换 |
| `rawfeat/hpatches.py` / `rawfeat/hpatches_report.py` | HPatches cache、单图评估和自动报告 |
| `configs/formal_v4.yaml` | **v4** 100000 更新正式训练配置 |
| `weights/v4/` | **v4** 训练权重、融合部署 `.pt`/`.onnx`、`contract_v1.json` 与 SHA256 清单 |
| `docs/results/v4/` | v4 正式 100k 训练曲线、配置、导出报告、四基准评估与验证快照 |
| `docs/results/hpatches_v4/` | v4 HPatches-V4N（`Contract V1` + `deploy`/`top1024`/`default`）全量评估摘要 |
| `weights/v3/` | v3 训练权重、融合部署 `.pt`/`.onnx` 和 SHA256 清单 |
| `docs/results/v3/` | v3 正式 100k 训练曲线、配置、导出报告与 COCO 验证快照 |
| `docs/results/hpatches_v3/` | v3 HPatches（`USAC_MAGSAC`）全量评估摘要 |
| `weights/v2/` | v2（Unprocessing）训练权重、融合部署 `.pt`/`.onnx` 和 SHA256 清单 |
| `docs/results/v2/` | v2 正式 100k 训练曲线、配置、导出报告与 COCO 验证快照 |
| `docs/results/hpatches_v2/` | v2 HPatches（Unprocessing）全量评估报告与延迟统计 |
| `weights/v1/` | v1（InvISP）训练 checkpoint 和 SHA256 清单 |
| `docs/results/hpatches_v1/` | v1 HPatches 完整评估摘要、延迟和典型可视化 |
| `docs/asset_provenance.md` | 官方资产、版本和数值域约定 |
