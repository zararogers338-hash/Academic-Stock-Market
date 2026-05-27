# Data Formats / 数据格式

## Structured CSV/Excel format / 结构化 CSV/Excel 格式

Recommended columns:

| Column | Meaning | 中文含义 |
|---|---|---|
| `date` | Time point | 时间点 |
| `p` | Paper count | 论文数量 |
| `c` | Citation count | 引用数量 |
| `r` | Review ratio | 综述比例 |
| `e` | Empirical ratio | 实证比例 |
| `g` | Citation concentration / Gini-like coefficient | 引用集中度 / 类 Gini 系数 |
| `n_new` | New author count | 新作者数量 |
| `x` | Social or media buzz | 社会或媒体热度 |
| `d` | Field duration | 领域持续时间 |

A sample file is included at:

```text
examples/sample_academic_field.csv
```

## Literature list mode / 文献列表模式

The parser can also infer time-series counts from literature lists containing years, BibTeX-like entries, or Web of Science-style `PY` year markers.

解析器也可以从包含年份、BibTeX 风格条目或 Web of Science 风格 `PY` 年份标记的文献列表中推断时间序列。
