# 数据来源与校验

运行 `python -m sdss_classifier download` 获取作业指定的 Kaggle CSV。下载接口无需凭证；原始 CSV 和 ZIP 被 `.gitignore` 排除。

- CSV：`SDSS_DR18.csv`
- SHA-256：`fc8aeac8176af9b37a46b2bff7798c06bb9ae779099afff6bfdfc85cc156911e`
- 原始大小：36,248,326 字节
- 原始记录数：100,000；字段数：43（42 个属性 + `class`）
- 类别：GALAXY=52,343；STAR=37,232；QSO=10,425
- 同一坐标的两条 GALAXY 记录保留第一条，得到 99,999 个对象。
- `objid` / `specobjid` 在源文件中已写为低精度科学记数法，不能恢复完整原始标识；本项目不以这些字段查询天体，以 RA/Dec 获取外部图像。
- 文件无普通空值，但 187 行包含共 235 个 `-9999` 测量缺失标记。
- `provenance.json` 记录实际下载/检查时刻及哈希。`results/external_sources.json` 保存图像的来源、坐标及校验和。

字段含义按 SDSS 同名字段给出；Kaggle CSV 缺少完整原始 SQL 查询及详细选择函数，普通 `u/g/r/i/z` 星等的具体测量口径不作额外假设。
