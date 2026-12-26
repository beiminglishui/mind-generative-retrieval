# 从研究问题定位到代码

入口是 [cli.py](../src/mind_retrieval/cli.py) 和 [pipeline.run](../src/mind_retrieval/pipeline.py)。主流程逐段消费请求，文章特征按 ID 复用。表内模块均位于 [src/mind_retrieval](../src/mind_retrieval)。

| 可验证的技术描述 | 主要实现 | 核查方法 |
|---|---|---|
| 解析与四段回放 | `data.parse/news/scan/windows/seconds` | 核对分区哈希、起止秒、标签数及重叠断言 |
| 冻结英文文本特征 | `encoding.Encoder`、`pipeline.add_articles` | 同一向量表交给 ANN 和量化器，比较缓存命中与版本 |
| 三级 RQ-VAE | `quantization.Residual/RQVAE`、`training.upstream` | 查看三项损失、梯度测试和 `diagnostics.json` |
| 阅读历史条件生成 | `generation.history/targets/Predictor` | 检查训练权重、未知 ID、完整词表对数概率 |
| 训练未见组合动态入库 | `indexing.Pool/Trie` | 查 `entry_new_path`，再查 `slices.unseen_new_path` 的进束与命中 |
| 动态热度、类目、BM25 | `indexing.Pool/BM25`、`retrieval.baseline` | 同秒快照和过期后 DF 测试，核查热度更新前后值 |
| 多头新闻推荐与向量召回 | `nrms.NRMS`、`indexing.VectorIndex` | 检查 D0 词表、冻结新闻编码、Flat 参考重合和耗时 |
| 约束搜索与选文 | `generation.beam_search`、`retrieval.select` | 穷举验证，按束宽对比扫描、精排与有效篇数 |
| 五路到六路固定预算增量 | `fusion.rrf/fuse/matched`、`experiment.Holdout` | 核查生成权重归零时的原序、加深和原始条数匹配对照 |
| 未见归因、路由上界 | `experiment.target_slices`、`evaluation.Evaluation/routing` | 联查 `lineage.json`、`system.json` 与逐目标整数分子 |
| 双因素与完整路径置换 | `quantization.assignment`、`training.train_head`、`evaluation.effects` | 对照四格原始命中数、前缀负载与置换进束率 |
| 置信区间与训练随机性 | `evaluation.bootstrap`、`configs/seeds.json` | 固定预测按用户抽样，独立训练分开查看 |
| 两级冻结排序与重训 | `ranking.Samples/features/rank` | 核查 D1 组数和曝光交集，比较四种组合及差中差 |
| 增益传递和失败漏斗 | `evaluation.decompose/funnel` | 按同一请求和新闻逐级复算，再与 `stages` 核对 |
| 成本与效果 | `benchmark.Timer/Benchmark/frontier` | 用 `timings.json` 复算同一计时范围的分位数 |
| 运行记录 | `utils`、`pipeline.metadata`、`report.render` | 比对配置、源码、依赖、模型哈希和报告计数 |

## 阅读顺序

1. [数据与时间](data_protocol.md)定义训练边界和目标分母。
2. [量化](semantic_quantization.md)和[动态索引](dynamic_index.md)解释从新文章到候选的状态变化。
3. [实验设计](experiment_design.md)和[评估](evaluation.md)解释控制变量、排序和差值。
4. [复现](reproducibility.md)、[性能](performance.md)与[技术审查](review.md)列出可执行入口和不能据此推断的结论。

## 仓库完整目录

```text
mind-generative-retrieval/
├── .gitattributes
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── README.md
├── configs/
│   ├── ablations.json
│   ├── demo.json
│   ├── large.json
│   └── seeds.json
├── constraints-cpu.txt
├── docs/
│   ├── architecture.md
│   ├── data_protocol.md
│   ├── dynamic_index.md
│   ├── evaluation.md
│   ├── experiment_design.md
│   ├── performance.md
│   ├── reproducibility.md
│   ├── review.md
│   └── semantic_quantization.md
├── pyproject.toml
├── scripts/
│   └── demo.ps1
├── src/
│   └── mind_retrieval/
│       ├── __init__.py
│       ├── benchmark.py
│       ├── cli.py
│       ├── data.py
│       ├── encoding.py
│       ├── evaluation.py
│       ├── experiment.py
│       ├── fusion.py
│       ├── generation.py
│       ├── indexing.py
│       ├── nrms.py
│       ├── pipeline.py
│       ├── quantization.py
│       ├── ranking.py
│       ├── report.py
│       ├── retrieval.py
│       ├── training.py
│       └── utils.py
└── tests/
    ├── conftest.py
    ├── test_controls.py
    ├── test_evaluation.py
    ├── test_models.py
    ├── test_pipeline.py
    └── test_temporal.py
```
