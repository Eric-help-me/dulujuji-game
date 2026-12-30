# S 系列：多时间尺度空间预测与全局注意力实验

独立于生产 R 系列，不覆盖原始模型。本目录公布 S12 阶段实际实现的研究源码，主要比较架构和固定搜索预算下表现。

## 架构

- 从固定的 R72 对照 b4c32 CNN、SWA 权重继承，新增 8 个当前棋局规则特征平面（可达/独占区域等）。额外卷积零初始化，初期保留原输出。
- 轻量 4 头 32 维全局自注意力残差，投影零初始化；原策略、价值和短期辅助头保留。
- 六个未来区域预测通道：双方在 1/3/5 个完整回合后的合法移动区域，终局或缺少完整未来状态使用掩码；训练时 masked BCE，系数 0.5。未来标签不参与模型输入。
- 使用纯本地 Torch PT2、原 C++ 游戏规则及相同 PUCT 进行两模型对照；不等同于生产 KataGo 搜索实现。Python/C++ 空间特征及真实自博弈标签验证代码均保留。
- 首轮实验用 R72 SWA 初始化，优化器采用 AdamW 并与生产 R 系列完全分开。留出的整局哈希划分只约束 S 系列优化，不能声称未被 R72 历史训练看到。

## 阶段结论

S12 共累计生成 176 局新自博弈、5,830 行新样本。固定 R72 对照，双方相同开局池、黑白交换配对，以下各 48 局：

| 比较预算 | S12 胜 | S12 负 | 胜率 |
|---|---:|---:|---:|
| 每子动作 24 次搜索 | 23 | 25 | 47.9% |
| 每子动作 35 ms | 19 | 29 | 39.6% |

没有验证稳定的同耗时棋力收益，**停止 S 系列继续训练，R 系列仍为生产主线**。这是有限样本对照实验，不据此断言架构永远无提升空间。当前 S 权重格式也不能直接由既有 Android KataGo 模型加载器读取。

## 重建和运行条件

先在本目录重建依赖（从独立目录运行，避免覆盖主线）：

```bash
bash ../../bootstrap.sh "$PWD/reach-live"
bash build_native_board.sh
g++ -shared -fPIC -O3 native_spatial.cpp -o libnative_spatial.so
python3 duel.py --check
```

Linux x86-64，Python 3.12，曾验证 Torch 2.16.0+cpu、NumPy；使用官方 CPU wheel 与纯本地 Torch。这里的 `reach-live/` 只用于原棋规和原 Python 模型代码，不是生产运行目录。

完整复现实验需要原 R72 可信训练检查点 `reach-live/live/R00072/train/checkpoint.ckpt`，原回放池及生成后的重新标注数据，以及对照/候选 PT2 推理图。这些私有训练产物不随公共代码发布。原实验将真实回放重新标注为短/长空间目标；新数据可用 `generate_selfplay.py` 与 `selfplay_targets.py` 独立重放验证。

取得所需数据后，原入口为：

```bash
python3 relabel_training.py reach-live/work/reach/selfplay relabeled --max-files 16
python3 train_candidate.py --epochs 2 --output-prefix S1
bash iterate_candidate.sh S1 S2 selfplay-s1-100 16 9912701
python3 validate_selfplay_targets.py --actual 'selfplay-s1-100/game-*.json'
python3 duel.py --baseline baseline-inference.pt2 --candidate S2-inference.pt2 --visits 24 --pairs 24 --opening-policy baseline --fast-features --output eval-visits.json
```

同耗时比较将 `--visits 24` 换为 `--seconds .035`，两者使用相同配对开局；命令中的模型、回放及检查点需事先生成。本次公开源码不附权重、原私密日志、原始回放、第三方模型密钥或账户信息，不承诺可在未提供实验数据的情况下重现历史数值。

依据上游 KataGo/KataGomo 开源许可，[LICENSE](../../overlay/LICENSE) 与 [CONTRIBUTORS](../../overlay/CONTRIBUTORS) 保留。
