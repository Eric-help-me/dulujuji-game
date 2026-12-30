# 堵路狙击 · Dulujuji

10×10 双阶段棋类游戏（每回合移动和放墙）与自博弈 AI 项目。原网页版游戏位于本仓库根目录和 `web/`。

## Reach AI

[训练引擎、源代码与实验说明](reach-ai/) · [空间预测/注意力实验](reach-ai/experiments/spatial-attention/) · [R194 最佳推理模型](reach-ai/models/Reach-R194.bin.gz)

基于开源 KataGomo 的 Dulujuji 分支，采用 MCTS、自博弈、PyTorch ResNet、可达区域辅助监督；将修改过的原始文件及训练、评测脚本公开，固定上游版本以便重建。

截至 2026-12-30：原主线已完成 R200、累计 53,312 局自博弈。R194 对 R179 在每个子动作同 24 次搜索预算下 29 胜 19 负（60.4%）；R199 对 R194 为 24:24，最佳仍为 R194。这些是模型对模型评测，不代表人类棋力等级。

引擎及训练代码的上游许可与贡献者声明见 [LICENSE](reach-ai/overlay/LICENSE)、[CONTRIBUTORS](reach-ai/overlay/CONTRIBUTORS)。
