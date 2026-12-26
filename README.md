# 动态新闻生成式召回｜语义路径生成与增量收益归因

[![Offline synthetic verification](https://github.com/beiminglishui/mind-generative-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/beiminglishui/mind-generative-retrieval/actions/workflows/ci.yml)

**已有向量召回，生成模型还能找到哪些新文章？** 在 MIND-large 的时序回放中，固定每组 300 个候选名额，比较加入生成通道前后命中的文章。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/retrieval-dark.png">
  <img src="docs/figures/retrieval.png" alt="已曝光的新闻按 RQ-VAE 路径动态入库。T5 根据阅读历史在活跃路径中解码，生成候选与五路召回融合。五路及六路各保留至多 300 篇，用同一套排序器排至前 50 和前 10。" width="900">
</picture>

新文章用 RQ-VAE 编码后挂到路径倒排表，生成模型无需重训。六路组在五路结果上增加生成通道 G，两组分别融合、截断，再逐篇追踪新增和丢失的命中。

**验证范围**　已实现训练、时序回放、对照实验、归因、排序和计时，并通过 CPU 合成数据端到端验证。**尚未运行 MIND-large**。独立增量是否为正、未见新闻是否受益、哪种束宽值得使用，均待真实数据检验。合成点击均匀抽样，不能据此判断推荐质量。

[快速运行](#快速运行) · [实验协议](docs/data_protocol.md) · [实现导航](docs/architecture.md) · [评估定义](docs/evaluation.md) · [审查与局限](docs/review.md)

## 两条链路共用一个时间快照

| 研究问题 | 如何验证 | 报告字段 |
|---|---|---|
| 模型冻结后能接入新文章吗 | 区分入库、进束、选文和最终命中 | `entry_new_path`、`path_hit`、`slices` |
| 已有向量召回还能补多少 | 五路与六路共用原通道结果和权重，另测重调、加深与原始条数匹配 | `groups`、`work` |
| 新命中能否抵消挤出 | 每个请求对可达点击做集合差，按整数汇总 | `counts`、`gain` |
| 分桶和解码各起什么作用 | 随机/语义分桶 × Flat/AR，另做整路径置换重训 | `effects`、`user_bootstrap` |
| 成本和收益如何权衡 | 固定排序器、束宽扫描、单请求实测、Pareto 前沿 | `stages`、`benchmark` |

## 快速运行

在仓库根目录使用 Python 3.11–3.13。建议新建虚拟环境，CPU 版 PyTorch 可先按[官方指引](https://pytorch.org/get-started/locally/)安装。安装依赖需要包源或本地 wheel。安装后演示和测试全程离线。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 可改用 .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
mind demo --out runs/demo
python -m pytest -q
```

`mind demo` 生成 MIND 格式 TSV，写入 Parquet，用 HashingVectorizer 和随机初始化的小型 T5、NRMS、RQ-VAE 真实训练，完成 D1 排序器拟合、D2 选择、D3 回放、双因素与置换实验、用户重采样和计时。演示用 4×4×4 码本。可先读 `runs/demo/report.md`，再核查 `report.json` 与 `targets.parquet`。运行文件均忽略提交。

## 语义路径和动态新闻

冻结英文编码器在标题、摘要、类别、子类别和高置信实体上生成 L2 归一化向量。ANN 与 RQ-VAE 共用同一份原始向量。默认码本 **32 × 16 × 8**，每层选最接近当前残差的码字，再减去它。三个位置使用独立 token 区间，最多 4,096 个桶。一个桶可挂多篇文章。

T5 读取以分隔符串联的历史路径，按三个位置做教师强制。每请求对去重后的点击目标均分权重，同路径合并时保留总权重。搜索每一步都先对**完整词表**计算 log-softmax，再仅扩展 Trie 中的活跃子节点。跨桶按路径对数概率、内容余弦、实体 Jaccard、时效性加权，桶内按文章信号选取。束宽 20、每桶 10 篇时 G 最多 200 篇，空位不补。

同秒请求共用一份快照。下图用同一篇新闻的两次曝光，说明系统如何更新它的过期时间。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/snapshot-dark.png">
  <img src="docs/figures/snapshot.png" alt="同一秒的请求读取相同的 24 小时活跃池，全部预测结束后再写入。再次曝光使版本递增，旧版过期事件失效，只有最新版本越过窗口才移除文章。" width="900">
</picture>

首次入池时更新路径倒排、Trie、FAISS 和 BM25。重复曝光会刷新文章的有效期和版本，旧版本的过期记录会被跳过。最后一次曝光恰好满 24 小时仍在窗口内，再过一秒才移除文章并关闭空前缀。

离线模式允许提前分批计算独立文章特征，入索引只发生在合法曝光提交时。训练期没出现过的合法组合可以开新桶。能挂入倒排不保证能被生成。详见[量化](docs/semantic_quantization.md)与[动态解码](docs/dynamic_index.md)。

与 [TIGER](https://arxiv.org/abs/2305.05065) 一样，项目使用内容语义 ID 和序列生成。这里保留路径碰撞，把文章身份交给动态倒排，并研究时序约束下的固定预算替换和下游传递。语义 ID 和未见物品召回已有研究基础。

## 时序与公平比较

D0 使用官方 train 的早段，内部再留时间窗选模。D1 用冻结模型回放，收集已曝光且带标签的候选组训练两级 LambdaRank。D2 选择融合与解码参数，保存锁定配置。D3 为官方 dev，继承 D2 的合法状态。只有 `[t−24h,t)` 中至少曝光一次且具备可用内容的新闻可检索。整秒先读后写，首次曝光只作可见时间代理。历史按原顺序保留最近 50 篇。

B 包括动态热度、类别、BM25 和 NRMS。B+ANN 是五路基线，B+ANN+G 是主比较组。两边在相同原通道输出上运行加权 RRF，最多取 300，生成权重归零必须逐请求恢复原序。另测 B+G、四路与五路各自的调权和加深对照。双因素比较单独使用预先固定的生成参数，避免向 D2 选中的模型倾斜。

记去重点击为 Y，当时可达目标为 T，五路和六路集合为 P、F。主指标按请求与新闻组成的目标微平均。

```text
g = |(F − P) ∩ T|        l = |(P − F) ∩ T|
ΔRecall@300 = Σ(g − l) / Σ|T|
未见切片对总增益的贡献 = Σ(g_unseen − l_unseen) / Σ|T|
```

新增目标即使进入前十，也可能被原命中的流失抵消。上半图沿生成通道追踪单个目标，下半图核对五路和六路在同一批可达点击上的净命中变化。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hit-flow-dark.png">
  <img src="docs/figures/hit-flow.png" alt="追踪五路未命中目标从生成路径到前十的去向。前 K 名净命中变化等于新增目标保留数减去五路独有目标保留数，再加共同目标保留数之差。" width="900">
</picture>

对每个 K，将各请求的净命中变化相加，再除以可达目标总数，得到微平均 Recall@K 的变化。

同时报告可达率、全部点击分母、请求平均、候选不足率、切片贡献和用户级配对 Bootstrap。原曝光列表的内容排序单独报告 AUC、MRR、NDCG，无法推断未曝光文章的真实相关性或线上 CTR。详见[实验矩阵](docs/experiment_design.md)。

## 接入 MIND-large

依照[官方条款](https://msnews.github.io/)自行准备有标签的 train 和 dev，每个子目录包含 `news.tsv` 与 `behaviors.tsv`。将 [BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) 的本地模型及 tokenizer 放在 `models/bge-base-en-v1.5` 或修改配置。代码不自动拉取模型。按实际时间检查 `quality.json`，确认 `cuts` 和设备配置后继续。

```bash
mind prepare --root data/mind-large --out runs/prepared
mind run --root data/mind-large --prepared runs/prepared --config configs/large.json --out runs/main
mind suite --root data/mind-large --prepared runs/prepared --config configs/large.json --suite configs/seeds.json --out runs/seeds
mind suite --root data/mind-large --prepared runs/prepared --config configs/large.json --suite configs/ablations.json --out runs/ablations
```

主运行已包含四格实验、置换、束宽和排序协同对照。两个 suite 会额外独立训练多轮。先估算成本，再按预先确定的假设执行。切勿根据 dev 成绩反选配置。[复现与输出说明](docs/reproducibility.md)列出检查点、缓存、配置与追踪字段。

## 性能边界

FAISS 默认 IndexFlatIP，HNSW 可选。对同一请求独立计时五路和六路，模块计时另跑，计时子集与全量指标分列。记录 P50/P95/P99、吞吐、内存、显存与净增保留率。分块读取与增量索引控制常驻开销，Python 回放、词项倒排、多头模型推理和用户重采样仍可能成为瓶颈。**未做全量压力测试、GPU 验证或线上实验**。见[资源估算与计时范围](docs/performance.md)。

## 参考资料

- [MIND 数据格式](https://msnews.github.io/assets/doc/introduction.md) · [Wu et al., ACL 2020](https://aclanthology.org/2020.acl-main.331/)
- [NRMS, EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1671/) · [T5, JMLR 2020](https://jmlr.org/papers/v21/20-074.html)
- [RQ-VAE, CVPR 2022](https://arxiv.org/abs/2203.01941) · [TIGER, NeurIPS 2023](https://arxiv.org/abs/2305.05065)
- [GENRE, ICLR 2021](https://arxiv.org/abs/2010.00904) · [The Faiss library](https://arxiv.org/abs/2401.08281) · [LightGBM LambdaRank](https://lightgbm.readthedocs.io/en/latest/Parameters.html#lambdarank_truncation_level)
