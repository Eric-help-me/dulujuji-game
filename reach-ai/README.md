# Reach AI · 堵路狙击

## 项目简介

在 10×10 棋盘上每回合包括移动与放墙，目标是限制对方可活动空间。引擎为 [hzyhhzy/KataGomo 的 Dulujuji 分支](https://github.com/hzyhhzy/KataGomo/tree/9af5383a55ceafb926c15d7a79f5ee5cc3b33cd3)，基于 KataGo 的搜索及训练框架。本目录公开主线实际改动；`overlay/` 内含完整修改后的源代码、配置、脚本，而非仅演示性伪代码。未修改的上游代码由固定 commit 恢复。上游项目及作者的许可证、贡献者声明保留。

- 10×10 双阶段合法着法与图搜索，轻量 CNN b4c32（4 个残差块、32 通道）。
- 可达区域辅助监督：放墙后对手合法移动区域，以及对手完成下一手后己方合法移动区域。
- 数据管线：引擎自博弈、NPZ 训练标签、滚动回放池、重采样训练、SWA 导出。
- 持续训练：单写入者锁、阶段性状态、检查点与重启，固定预算对弈晋级评估。
- Android 交互分析方向支持模型切换、选点访问占比与胜率；本目录不是 Android 安装包。
- 本项目独立实验过显式全局可达/独占区域特征、1/3/5 完整回合未来区域标签及轻量全局自注意力，实验未证明稳定同耗时优势；未合入本主线。[独立实验源码与对照结果](experiments/spatial-attention/)。

## 真实训练与评测快照

截至 2026-12-30 R200：53,312 局、2,757,281 行累计自博弈数据、6,330,496 个训练样本使用次数（含重采样）。每轮 256 局、每个子动作最多 100 次搜索；评测每个子动作同 24 次搜索、黑白各 24 局，至少胜 27/48 才晋级。

| 候选 | 参考 | 胜-负 | 是否晋级 |
|---|---|---:|---|
| R179 | R154 | 30-18 | 是 |
| R194 | R179 | 29-19 | 是 |
| R199 | R194 | 24-24 | 否 |

最新训练轮不是最佳，**R194 是本次发布的最佳推理权重**。R200 是训练进度快照。结果为有限样本的模型对模型对弈，并非人类等级或经过独立统计显著性验证的指标。

## 重建源代码

在 Linux / WSL2、Git、Python 3 环境执行：

```bash
git clone https://github.com/Eric-help-me/dulujuji-game.git
cd dulujuji-game/reach-ai
bash bootstrap.sh ./engine
cd engine
```

`bootstrap.sh` 将克隆固定上游 commit 并叠加本目录的所有实际修改，保留上游其余源码与第三方版权声明。**目标目录必须不存在**，以免覆盖已有修改或训练数据。

### CPU 编译及分析

```bash
sudo apt-get install -y build-essential cmake libeigen3-dev libzip-dev zlib1g-dev
bash build-engine.sh
python3 analyse.py --model models/Reach-R194.bin.gz --visits 128
python3 analyse.py --model models/Reach-R194.bin.gz --moves e4 f5 g6 d3 --visits 128
```

引擎使用 Eigen CPU 后端。坐标按视频棋谱左上 a1 至右下 j10。每手依次输入移动与墙位。实际 CPU 训练/导出/重载/模型对弈已验证；本次公开 Bootstrap 重建方式尚未重新运行整个构建。

### 训练及复现实验

- 训练环境：Python / PyTorch 2.5.1、NumPy、packaging；实际云端训练采用 CPU，GPU 路径保留未验证硬件兼容性。
- `dulu/run.sh check reach` 可运行小批量自博弈、规则及标签检查。已有 CPU 引擎可用 `ENGINE="$PWD/katago" bash dulu/run.sh check reach`。该检查生成新数据并执行 shuffle，需要安装 NumPy 等依赖。
- `dulu/run.sh round reach` 是 CUDA 编译和单轮训练入口；需预先配置 CUDA 工具链、cuDNN 与 PyTorch GPU。对公开源代码重建的空工作目录，可开启新训练实验；这不是自动恢复 R200。
- `trainer.py` / `ensure.sh` / `cycle.sh` 为原持续训练与检查点恢复路径，依赖对应完整 `live/`、`work/`、优化器状态和滚动回放池。仅在已具备相应训练断点并确认目录结构后运行。创建 `STOP` 可停止新阶段，`python3 trainer.py status` 查看状态。
- **公开仓库不含整批自博弈数据、优化器断点、运行日志或私有备份，不能仅凭推理模型重现完整训练断点。** 推理权重可独立加载；继续精确训练需另持合法检查点。

## 文件布局

- `overlay/cpp/`：构建选项及原引擎训练标签写入改动。
- `overlay/python/`：自博弈数据 shuffle、PyTorch 训练及模型导出源代码。
- `overlay/dulu/`：游戏重放验证、训练参数、单轮训练和 smoke 测试。
- `overlay/trainer.py` 等：循环训练、锁、评测晋级、恢复和导出。
- `models/Reach-R194.bin.gz`：最佳 SWA 推理模型，SHA256 `7d73b2a740e312ae1c0ef6b8fcf4339725566ff0ec0c46dd0756e4451eeb0a45`。
- `metrics/R200.json` 等：公开训练统计快照及评测结果。

## 许可

代码基于 KataGomo / KataGo 开源项目，保留 `overlay/LICENSE`、`overlay/CONTRIBUTORS` 和 Eigen MPL 2.0 文本，重建会保留所有上游第三方声明。
