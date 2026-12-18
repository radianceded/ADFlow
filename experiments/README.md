# 实验复核说明

本次补测跨 2026 年 12 月 17 日晚至 18 日。正式结果和预实验在 18 日完成。日志按北京时间记录。源代码、数据和权重清单见 input_manifest.csv，代码版本与环境见 versions.json。

## 无需显卡复核

从仓库根目录运行 `python verify.py`。脚本使用 Python 标准库，从分次记录复算预测误差统计并检查控制组、蒸馏批数和训练更新。三项工作分别保存在 results、mpc 和 led_cuda。发布包还提供本地训练的检查点和逐条误差数组。公开材料不包含原始数据集、真实未来轨迹或组内表格。

下列脚本以本目录为工作目录。重跑时建议使用独立副本并准备相应的上游代码、模型和数据。使用 `aggregate.py` 重新生成全部统计前，需先完成 LED、MoFlow 和 MPC 重跑，生成包含候选与参考轨迹的完整本地数据。

## Q2-01　LED

- 固定 [LED 源码](https://github.com/MediaBrain-SJTU/LED/tree/aae048a85292a24c2218de5fe9b4d20d3542bf04)。由[作者网盘](https://drive.google.com/drive/folders/1Uy8-WvlCp7n3zJKiEX0uONlEcx2u3Nnx)下载 data 和 results/checkpoints 放到 LED 下。使用 led_augment.yml、base_diffusion_model.p 和 led_new.p。大文件均以清单的哈希为准。
- 在新的实验副本运行 `python led_run.py`。采用原数据加载、模型和五次去噪循环，把固定的设备迁移改为按后端选择。官方模型设为 eval，推理 FP32，批量 8。LED 在 NBA 上以 94/28 为坐标换算系数。该子集不能与全量论文数据直接比较。模型注入噪声很小，三次波动接近零。
- 初始化训练单独随机起步，种子 71，AdamW 学习率 0.001，梯度裁剪 1，保留原时间加权损失及去噪器的训练模式，只更新初始化模块。updates.csv 的 probe_delta_l2 对应 var_decoder.layers.0.weight 的改变量。
- 已准备 MUSA 入口，但未在摩尔设备上试运行。安装匹配设备的 torch_musa 后，在 Linux 以 `LED_DEVICE=musa python led_run.py` 生成三次记录。与本次 led_cuda 并列放置后执行 `python compare_led.py`。若算子不支持，请保留异常，不能回落到 CPU 再按 MUSA 报告。

## Q2-02　MoFlow 与学生

- 固定 [MoFlow 源码和预处理数据](https://github.com/DSL-Lab/MoFlow/tree/f1b89b0e80ce95646214923e271e3c280d305cfa) 于 MoFlow 目录。[权重来源](https://huggingface.co/fyxfelixfu/moflow/tree/07dfd65a0bae6122cd5eb97e82f107fceff8cdc2) 中 ETH-UCY 和 SDD 仅提供教师，使用每个子目录的 checkpoint_best.pt 与 cor_fm.yml。加载 model 而非 EMA，调用原 FlowMatcher、ETHMotionTransformer、ETHIMLETransformer 和 IMLE。公开数据的 original 划分，UNIV、ZARA1、SDD 的训练集分别有 9,231、28,010、8,985 条。每个样本单对象，旋转索引 6，仅用训练集确定归一化范围。
- 教师 10 步 lin_poly，p=5，long_step=1000，tied_noise，保留原 20 候选。官方示例的 100 步采样仅用于单次试跑，未混入正式统计。正式结果统一 10 步。使用 PyTorch high 矩阵乘精度，测试批量 384。分时长、逐种子及均值与样本标准差见 results。SDD 预处理数据没有可核验的视频场景名，以原始测试行号从零记录，未虚构地点分组。
- 训练集采样与教师生成种子 2026。每个子集 4 批，每批 256 个输入。NPZ 同时保存行号、历史、未来、20 个最终归一化候选、还原轨迹、评分和时间步。只保存最终蒸馏目标，未保存全程潜变量。CPU 内存为进程累计峰值，包含此前评测。显存为 torch.cuda 的当段最大已分配值，不能当作全卡占用。
- 本地学生沿用教师的上下文编码与可兼容解码参数，Chamfer 集合损失，M=4，K=20，批量 64，AdamW 学习率 0.0001。前 8 轮种子 71，追加 8 轮从同一检查点重启优化器，种子 72。损失记录第二列为裁剪前梯度范数。3 个推理种子不等于 3 次重新训练。两阶段均不足以声称完成论文复现。
- 在空白重跑目录依次运行 `python mo.py` 和 `MO_RUN=extended python mo.py univ zara1 sdd`。Windows PowerShell 第二步先设 `$env:MO_RUN='extended'`。脚本跳过已缓存的预测，因此独立重跑应使用新的 mo10 目录。首轮 UNIV 的 3,072 条试评保留于 mo10/univ，正式统计只取 mo10/univ_all，避免重复计数。其余数据直接取各自子目录。student 为 8 轮，continued 为 16 轮。pairs 的改善比例是先对同一条样本的 3 个推理种子求均值再比较，区间为 0 至 1。

## Q2-03　Diffusion Planner

- 固定[模型代码](https://github.com/ZhengYinan-AIR/Diffusion-Planner/tree/a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df)及[作者权重](https://huggingface.co/ZhengYinan2001/Diffusion-Planner/tree/ae5baf1c57229c53f6309332df960ae27d35333f)。使用 nuplan-devkit v1.2。将代码放到 Diffusion-Planner，权重和 args.json 放到 weights。执行 `python dpcheck.py` 可检查配置和合成输入。已匹配 276 项 EMA 状态，模型输出形状为 1×11×80×4，全部有限。
- val 下是 14 类场景和 1,118 个待筛选编号。未接入 nuPlan 验证数据库和对应地图。NR、R 的有效数与评分均为空。NAVSIM 无法替代这两项。
- 按作者说明在 Linux 安装开发包，配置 NUPLAN_DEVKIT_ROOT、NUPLAN_DATA_ROOT、NUPLAN_MAPS_ROOT、NUPLAN_EXP_ROOT。运行 `python val14_start.py` 只打印命令，准备好资源后加 --run 才会顺序启动双模式仿真。基于官方 runner 改成单卡顺序执行，本次仅检查命令生成。应保存实际筛选清单、失败清单、运行日志和 metric_aggregator 输出。

## Q2-04　MPC 与下一期航向对照

- 控制器使用项目的 mpc_orig.py。只在本地运行 `python replay.py`。它读取原脚本并排除 CyberRT 导入和固定系统路径，不启动发布器。消息定义及 Borregas Ave 地图固定在 [Apollo v9.0.0](https://github.com/ApolloAuto/apollo/tree/v9.0.0/modules)。如需重建消息，请把 grpcio-tools 和 protobuf 安装到 lib 后执行 `python apollo_fetch.py`。
- 直行取 lane_19，转弯连接 lane_13、36、15，三次样条按弧长重采样。每种速度有三组扰动，非独立随机复测。仿真参数按原脚本的 MKZ，轴距 2.85 米，步长 0.1 秒，预测 5 步，转角限幅 35 度，速度取 1.2 与 1.5 米/秒。实际未改变载荷。原脚本声明了转角变化率上限，但没有在求解约束中直接施加。
- v3 使用参考航向，measured 使用当前仿真航向。求解后按原脚本生成 51 点消息并读回，验证自发消息不会覆盖参考。两组均用第一步控制量从车辆当前状态推进。误差取相对最近参考点沿其法向的投影绝对值，按步平均，再对三组等权。定时域结束，不把未到终点当作已到达。两组 5,496 步未触发 PID。求解耗时包含建模，不含消息传输，未接入在线控制系统。

## NAVSIM 补充记录

[轻量规划头](navsim/metrics.csv)按三个随机种子分别训练与评估。模型选择依据为一步验证 ADE，多步结果未独立调优。[MeanFuser](navsim/mf_summary.csv) 使用同一模型的 8 个候选，直接平均获得 46.58 PDMS，ARM 重建为 58.69 PDMS。该组仅有一个训练种子，训练始终包含 ARM 损失。两组均未加载完整视觉模型权重。

来源包括 [NAVSIM v1.1](https://github.com/autonomousvision/navsim/tree/v1.1)、[OpenScene](https://huggingface.co/datasets/OpenDriveLab/OpenScene) 和 [MeanFuser](https://github.com/wjl2244/MeanFuser/tree/8de8ba6244834645192e318dcc437d124cfd6872)。各上游项目和数据的许可分别适用。
