# 复现与产物

## 环境

从仓库根目录执行。依赖范围在 `pyproject.toml`，本地验证的核心版本在 `constraints-cpu.txt`。可用 `python -m pip install -c constraints-cpu.txt -e ".[test]"` 复现对应版本。按设备从 PyTorch 官方安装相应构建，再安装其余依赖。CI 使用独立 CPU 版本检验兼容性。训练和测试不需要 Hugging Face 访问令牌。

```bash
mind demo --out runs/demo
python -m pytest -q
mind suite --synthetic --root runs/demo/synthetic --prepared runs/demo/prepared --config configs/demo.json --suite configs/seeds.json --out runs/demo-seeds
mind suite --synthetic --root runs/demo/synthetic --prepared runs/demo/prepared --config configs/demo.json --suite configs/ablations.json --out runs/demo-matrix
```

合成器使用独立的数据种子和均匀的曝光、点击抽样，三次训练使用同一批输入。新闻编号 0 的曝光间隔用于覆盖过期与再激活。高碰撞和未见路径组合另由单元测试直接构造。种子控制 PyTorch、Python 和 NumPy。GPU 算子、并行浮点规约、依赖和硬件变更仍可能改变结果。训练种子不能消除日志选择偏差。

## 真实实验运行顺序

1. 按 MIND 研究许可获取 MINDlarge_train 和 MINDlarge_dev，分别解压到 `data/mind-large/train`、`data/mind-large/dev`。只需两个 TSV。可选未标注 test 只做质量统计。无需下载实体 embedding、新闻网页或 T5 权重。
2. 将完整英文 BGE tokenizer 和模型保存到 `models/bge-base-en-v1.5`。切换 E5 时设置 `encoder.backend` 为 `e5`，填写模型目录与实际 hidden_size。建议路径相对项目根目录。
3. 运行下列第一条，核对时间、标签与缺失，按实际边界确定 `cuts`。`configs/large.json` 默认按 train 日志时长的 45%、55%、80% 划分，属于运行初值。GPU 资源有限时先缩小 batch。没有 CUDA 时设置 `device` 为 `cpu` 并关闭 amp。
4. 在查看 D3 前明确主比较、对照矩阵和种子。运行下面的主实验及预定对照。suite 逐个覆盖顶层配置，复杂对象整体替换。

```bash
mind prepare --root data/mind-large --out runs/prepared
mind run --root data/mind-large --prepared runs/prepared --config configs/large.json --out runs/main
mind suite --root data/mind-large --prepared runs/prepared --config configs/large.json --suite configs/seeds.json --out runs/seeds
mind suite --root data/mind-large --prepared runs/prepared --config configs/large.json --suite configs/ablations.json --out runs/ablations
```

`run` 依次执行内容特征、D0 训练、索引、D1 排序训练、D2 锁定和 D3 评估。`suite` 共用预处理表和内容缓存，分别训练并生成独立报告。`seeds.json` 包含 17、29、43。`ablations.json` 中 reference 是单点配置对照，比较时不要混用主运行调参后的结果。

## 恢复与缓存

- 同一命令和同一输出目录可恢复已完成的 epoch。`*.last.pt` 保存进度、优化器、梯度缩放器与模型，`*.pt` 保存验证最优权重。每轮重设与 epoch 关联的种子，未完成的轮次从头开始。
- D2 完成后提交快照，Flat 模式重跑可跳过 D0–D2 索引回放与排序训练，重新生成整个 D3。HNSW 重放以恢复图的演化。单个请求中途无法断点继续。
- 内容缓存键包含编码器配置、源文件和模型文件摘要、依赖版本及拼接文本。更换数据、源代码、运行参数或受跟踪的依赖时使用新目录。预处理复用时验证源 TSV 与 Parquet 摘要。禁止并发写同一输出目录。
- 本地运行目录包含用户和新闻标识、模型与使用记录。只在符合授权的环境保存。不要将运行目录提交到代码仓库。

| 本地文件 | 用途 |
|---|---|
| `quality.json`、`train.parquet`、`dev.parquet` | 预处理目录内的质量和有序请求 |
| `manifest.json`、`models.json` | Git 版本、源码哈希、环境、配置、数据与模型版本 |
| `lineage.json`、`system.json`、`lexicon.json`、`paths.json` | 上游、系统使用边界及编码 |
| `locked.json`、`d2.snapshot.json` | 调参计数、锁定参数、D1 组数与回放状态 |
| `report.md`、`report.json` | 人读简报和未舍入汇总 |
| `diagnostics.json`、`timings.json` | 各映射末态分布和独立计时请求 |
| `targets.parquet` | 按请求持久化，顶层 id、user、second、snapshot、payload |
| `summary.json` | 多组运行的种子、版本与阶段净差 |

查看一条轨迹可执行以下代码。默认大规模配置保存历史、生成束、预算和每个目标的状态。`trace=full` 还保存所有主通道候选分数、融合和排序明细。

```python
import json
import pyarrow.parquet as pq

file = pq.ParquetFile("runs/demo/targets.parquet")
row = next(file.iter_batches(batch_size=1)).to_pylist()[0]
print(row["id"], row["snapshot"], json.loads(row["payload"])["targets"])
```
