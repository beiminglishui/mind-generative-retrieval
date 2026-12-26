"""Compact human-readable companion to the full precision JSON report."""


def render(r: dict) -> str:
    def pct(v):
        return "—" if v is None else f"{v:.3%}"

    c = r["counts"]
    name = "合成数据 · 仅供流程验证" if r["synthetic"] else "本地输入 · D3 留出集"
    lines = [
        f"# 动态召回评估 · {name}",
        "",
        f"共 {c['requests']} 个请求，{c['clicks']} 个去重点击目标，其中 {c['targets']} 个可达。",
        f"六路相对五路新增 {c['added']} 个命中，丢失 {c['lost']} 个，净变化 {r['net']} 个。",
        "",
        "## 动态池召回",
        "",
        "| 方案 | 微平均 R@300 | 请求平均 | 全部点击 | 不足率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, g in r["groups"].items():
        lines.append(
            "| "
            + n
            + " | "
            + " | ".join(pct(g[k]) for k in ["micro", "macro", "all_clicks", "short"])
            + " |"
        )
    lines += [
        "",
        "## 冻结排序器",
        "",
        "| 深度 | 五路 | 六路 | 新增存活 | 旧目标损失 | 共同命中净变 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in r["stages"].items():
        s = v["counts"]
        lines.append(
            f"| {k} | {pct(v['p'])} | {pct(v['f'])} | {s['new']} | {s['removed']} | {s['common']} |"
        )
    lines += ["", "## 原曝光列表的内容相似度排序", ""]
    lines.extend(
        f"- {k}  {pct(v['mean'])}（{v['valid']} 条有效请求）" for k, v in r["official"].items()
    )
    lines += [
        "",
        "## 单请求计时子集",
        "",
        "| 束宽 | 请求数 | 五路 P99 ms | 六路 P99 ms | 六路 R@300 | 六路 R@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in r["benchmark"]["rows"].items():
        lines.append(
            f"| {k} | {v['counts']['requests']} | {v['ms']['five']['p99']:.3f} | {v['ms']['six']['p99']:.3f} | {pct(v['recall300'])} | {pct(v['recall10'])} |"
        )
    lines += ["", "完整计数、置信区间、切片和消融见同目录 report.json。空分母以横线表示。"]
    return "\n".join(lines) + "\n"
