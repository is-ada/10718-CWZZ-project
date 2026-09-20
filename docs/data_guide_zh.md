# 数据内容、格式与 booking time

当前数据供同一批航班上的历史频率/天气规则 baseline、树模型和 zero-shot LLM
使用。原始数据、清洗后的事实表、预测特征、真实标签分别保存。环境配置见
[README](../README.md)，来源链接与完整处理规则见[英文数据说明](data_guide.md)。

处理后的数据已按年份发布为仓库的 GitHub Release 附件。配置好 Python 环境后运行
`python scripts/download_prepared_data.py`，即可恢复全部特征、标签和自选 booking
所需的清洗历史数据；下载约 13.21 GiB，恢复后约 13.35 GiB。私有仓库使用已有的
Git HTTPS 登录凭据，或环境变量 `GH_TOKEN` / `GITHUB_TOKEN`。脚本逐文件校验
SHA-256，并重建本机 DuckDB 路径。仅使用固定快照可以添加 `--profile models`。
完整说明见[数据分发文档](data_distribution.md)。

**实际下载和处理的范围。** 以下数字来自本次
[全量验证报告](../data/reports/summary.json)，不是估计值。

| 内容 | 当前范围 |
|---|---|
| 航班 | 2016-01 至 2026-06，共 126 个月、63,052,725 条清洗后记录 |
| 纳入条件 | 起点或终点至少有一个属于配置中的 30 个核心机场 |
| 实际涉及机场 | 372 个，包含核心机场及其对端机场 |
| 天气 | NOAA LCDv2，共 49,422,311 条清洗后的小时级 METAR/SPECI 观测 |
| 天气站 | 372 个；请求 2015–2026 年文件，2015 年支持最早航班的时间边界 |
| 天气源文件 | 4,464 个站年请求中，4,439 个文件可用，25 个为源站 404；4,389 个包含所需小时观测 |
| 存储量 | 原始文件约 38.35 GiB，清洗和特征文件约 13.35 GiB；运行还需要临时空间 |

不是所有美国航班都在最终建模表中：BTS 有 Reporting Carrier 的覆盖边界，项目
又按 30 个核心机场筛选。对端机场的数据也仅包含与核心机场有关的航班。
下载的 BTS ZIP 保留全国原始记录，筛选发生在清洗阶段。天气的 2026 年文件是
下载时的年内快照，不代表完整 2026 年；模型只能使用各次查询截止时间之前的观测。

**一行是什么。** 原始清洗航班表的一行表示“某日的一次计划航班运行”，不是某个
旅客、某张机票或某条航线。`flight_id` 是日期、承运人、航班号、起终点和计划
起飞 HHMM 组合的稳定哈希，用于关联不同表。每个航班可以产生多个 booking 查询；
此时一行表示“一个航班在一个 booking time 下的一次预测请求”，另用 `query_id`
区分。多个查询共享该航班的最终标签，不能当成多个相互独立的航班随机切分。

**特征包含三类信息。** 以下数量只计算模型输入，不包含 ID、审计时间、split 和标签。

| 输入版本 | 组成 | 模型特征数 |
|---|---|---:|
| 已缓存的 `booking/` | 18 个计划特征 + 28 个历史特征，起飞前 30 天快照 | 46 |
| 已缓存的 `travel_day/` | 计划 + 历史 + 两端各 21 个天气特征，起飞前 2 小时 | 88 |
| 自选 booking time，默认 | 计划 + 重算历史 + `lead_time_hours` | 47 |
| 自选 booking time，启用天气 | 上述输入 + booking 当时的两端天气 | 89 |

计划特征如下。日期、时刻来自计划信息；实际延误不参与这些字段的构造。

| 字段 | 含义 |
|---|---|
| `carrier`, `carrier_dot_id` | 承运人代码、DOT 承运人标识 |
| `flight_number` | 航班号，按类别字符串保存 |
| `origin`, `destination` | 起点、终点 IATA 机场代码 |
| `scheduled_departure_hhmm`, `scheduled_arrival_hhmm` | 当地计划时刻，HHMM 数值编码；例如 930 是 09:30，不是 930 分钟 |
| `scheduled_elapsed_minutes` | 计划飞行/运行时长，分钟 |
| `distance_miles` | 航程，英里 |
| `year`, `month_of_year`, `day_of_month`, `day_of_week` | 计划航班日期特征；星期按 ISO，周一为 1 |
| `departure_hour`, `arrival_hour`, `is_weekend` | 计划小时和周末标志 |
| `origin_is_core`, `destination_is_core` | 是否属于配置的 30 个核心机场 |
| `lead_time_hours`，仅自选时间接口 | 从 booking time 到计划起飞还剩多少小时 |

历史特征在四个层次上分别计算，每层 7 个指标，共 28 个。

| 层次 | 分组条件 |
|---|---|
| `flight` | 同承运人、航班号、起点、终点 |
| `route` | 同起点、终点，跨承运人汇总 |
| `carrier` | 同承运人，在项目保留范围内的航班 |
| `global` | 项目保留范围内的全部航班 |

字段名是 `history_{层次}_{指标}`，例如 `history_route_cancel_rate`。

| 指标后缀 | 含义 |
|---|---|
| `n_flights` | 历史窗口内计划航班数，包含取消航班 |
| `n_completed` | 可用于条件延误标签的航班数：未取消、未备降且有到达延误值 |
| `cancel_rate` | 取消数 / `n_flights` |
| `delay_lt15_rate` | 小于 15 分钟的比例，分母为 `n_completed` |
| `delay_15_59_rate` | 15 至不足 60 分钟的比例，分母同上 |
| `delay_ge60_rate` | 至少 60 分钟的比例，分母同上 |
| `mean_arrival_delay_minutes` | eligible completed 航班的平均有符号到达延误；提前到达可以为负 |

没有历史样本时，计数为 0，比例和均值为缺失。不要把“无历史”解释成“取消率为 0”。
历史频率 baseline 的固定回退和 smoothing 单独在 `empirical_probabilities` 中实现。

天气字段分别有 `origin_` 和 `destination_` 前缀。每端 21 个模型特征：

| 后缀 | 单位/含义 |
|---|---|
| `temperature_c`, `dew_point_c` | 气温、露点，摄氏度 |
| `relative_humidity_pct` | 相对湿度，百分比 |
| `wind_speed_mps`, `wind_gust_mps`, `wind_direction_deg` | 风速、阵风，米/秒；风向，度 |
| `visibility_km` | 能见度，公里 |
| `altimeter_hpa`, `station_pressure_hpa` | 高度计气压、站点气压，hPa |
| `precipitation_mm`, `precipitation_trace` | 小时降水量，毫米；微量降水标志 |
| `ceiling_m`, `no_ceiling_reported` | 云底高，米；报告中无构成 ceiling 的云层标志 |
| `thunderstorm`, `snow`, `freezing_precipitation`, `fog`, `rain` | 雷暴、雪、冻降水、雾、雨标志 |
| `numeric_quality_flag_count` | 数值字段质量异常数量 |
| `weather_age_minutes`, `weather_missing` | 观测距查询的分钟数，以及是否没有可用观测 |

同一行两端天气都以同一个 booking/prediction cutoff 查询。终点天气也不是预计
到达时刻的天气。LCD 是观测数据，不包含提前数天发布的天气预报。`include_weather`
只是允许使用 booking 当时已经发生的天气，不会提供未来天气。

**标签独立保存。** 标签允许用于事后训练和评分，不能作为本次预测输入。

| 字段 | 类型与定义 |
|---|---|
| `is_cancelled` | 0/1，二分类目标，覆盖所有接受的航班 |
| `is_diverted` | 0/1，备降标志，用于审计和选择延误任务人群 |
| `arrival_delay_minutes` | 到达延误分钟数，可能为负或缺失 |
| `delay_class` | 可空整数：0 为 <15，1 为 15–59，2 为 ≥60 分钟 |
| `delay_label_eligible` | 未取消、未备降、到达延误已记录 |
| `flight_id`, `flight_date`, `split` | 关联和样本划分信息；自选查询额外有 `query_id` |

取消、备降或缺少到达标签的航班，`delay_class` 为 null，不能填成 0。三个延误
概率的条件是“未取消、未备降且有可观测到达标签”，比泛指的“完成航班”更窄。
`for_task("delay")` 和 `load_dataset(task="delay")` 自动应用该选择条件。

**文件格式和读取方式。** 主格式为按月分区的 Parquet，使用 Zstandard 压缩，
保留字符串、整数、浮点数、布尔值、时间戳以及真正的 null。无需先转成 CSV。

| 路径 | 粒度、用途 |
|---|---|
| `data/raw/bts/*.zip` | BTS 原始月度全国归档 |
| `data/raw/noaa_lcdv2/YYYY/*.csv` | NOAA 原始站年归档；相邻 JSON 记录 URL、下载时间、SHA-256 等 |
| `data/interim/flights/YYYY-MM.parquet` | 一航班一行；清洗后的计划、实际结果和审计字段 |
| `data/interim/weather/YYYY/STATION.parquet` | 一站点一观测时刻一行；UTC 时间和清洗后的天气 |
| `data/processed/airports.parquet` | 机场、时区、气象站及匹配来源/距离 |
| `data/processed/{booking,travel_day}/YYYY-MM.parquet` | 固定时点的安全特征与审计 metadata |
| `data/processed/labels/YYYY-MM.parquet` | 独立标签表 |
| `data/processed/feature_schema.json` | 两种固定快照的特征白名单、类别字段、标签定义、配置 |
| `data/flight_delay.duckdb` | 查询上述 Parquet 的视图目录，不是又一份全量副本 |
| `data/reports/data_dictionary.csv` | 每张全量表的字段名、实际 DuckDB 类型、是否为模型输入 |
| `data/processed/llm/*.jsonl` | 固定快照的 LLM 请求样本，每行一个 JSON；真值在单独的 labels Parquet |
| 自选 booking 输出目录 | `features.parquet`、`labels.parquet`、`schema.json`、`inputs.jsonl` |

时间规则：`flight_date` 是当地计划航班日，不带时区；各种 `_utc` 字段是带 UTC
时区的时间戳。HHMM 是当地钟面编码，不能直接与 UTC 截止时间比较。处理程序使用
机场 IANA 时区转换，并处理跨日；夏令时歧义或不存在时刻保留无效标志。

特征表中的 metadata 包括 `prediction_cutoff_utc`、计划起降 UTC、历史窗口起止、
`history_full_window_available` 和 `timestamp_valid`。启用天气时还保留两端站号
和观测 UTC。安全加载器返回 `(X, y, metadata)`；`X` 只含白名单中的列。不要把整张
`flights` 或关联标签后的 `*_dataset` 直接送入模型：其中含真实到达延误、实际起降
时刻、延误原因、取消原因、机尾号等事后信息。

自选查询的 `schema.json` 另外记录字段类型、实际配置和可用性假设。`inputs.jsonl`
每行包含 `query_id`、`flight_id`、`system` 和 `input`；`input` 包含当时的特征
及窗口说明，不包含真实取消/延误。相同请求导出给非 ML、树模型和 LLM，可按
`query_id` 对齐评分。CSV 仅用于请求清单和小型预览，不承载全量训练数据。

**booking time 可以自由选定。** 必须带时区，而且严格早于计划起飞。以下三种
形式互斥：每行自己的 `booking_time`；所有行共用一个绝对时间；距各航班起飞
固定小时数。API 会重新聚合历史和查找天气，不会仅修改旧特征上的时间戳。

```python
import duckdb
import pandas as pd
from flight_delay.booking import build_booking_dataset
from flight_delay.dataset import empirical_probabilities

with duckdb.connect("data/flight_delay.duckdb", read_only=True) as con:
    requests = con.sql("""
        SELECT flight_id FROM flights
        WHERE flight_date = DATE '2025-07-15' AND timestamp_valid
        ORDER BY flight_id LIMIT 20
    """).df()

batch = build_booking_dataset(requests, booking_time="2025-07-01T12:00:00Z")
X, y, metadata = batch.for_task("cancellation")
non_ml_probabilities = empirical_probabilities(X)
batch.save("data/processed/my_booking_queries")

# 另一种方式：对每个航班在起飞前 7 天查询。
batch_7d = build_booking_dataset(requests, lead_time_hours=7 * 24)

# 逐行时间：requests.csv 包含 flight_id,booking_time，可加 query_id。
# batch = build_booking_dataset(pd.read_csv("requests.csv"), include_weather=True)
```

默认历史窗口长度 `W=30` 天，假设 BTS 发布延迟 `L=90` 天。令 `D` 为所选
booking time 的 UTC 日期，则允许的历史航班日期为：

```text
[D - (L + W), D - (L + 1)]，两端都包含
默认：[D - 120 天, D - 91 天]
```

例如 `booking_time=2025-07-01T12:00:00Z`，默认历史窗口是
**2025-03-03 至 2025-04-01**。6 月已经结束的航班也不能自动认为在 7 月 1 日
已通过 BTS 月报发布。`history_window_days=365` 可以使用更长的过去窗口；
下载的数据保留了全部历史，而当前 baseline 默认选取其中 30 天作为统计摘要。

天气需满足 `observation_utc <= booking_time - 15 分钟`，且距 booking 不超过
3 小时；否则对应观测/测量为 null，`weather_missing=True`。不向前查找、不用未来
天气插值、不用未来到达天气。改变 booking time 后，上述所有时间边界跟着改变。

全量月度 `booking/` 保留为起飞前 30 天的参考快照，新接口按需生成其他时间。
对于大实验，按批提交请求并写入不同输出目录；不要一次把六千多万行读入 pandas。
固定快照的大规模读取可以使用 `flight_delay.dataset.iter_batches` 或 DuckDB SQL。

**训练与评估也必须遵守 booking time。** 现有 split 按航班当地日期划分：

| split | 日期 | 航班数（未过滤 warm-up / 无效时间） |
|---|---|---:|
| train | 2016–2023 | 46,728,869 |
| validation | 2024 | 6,579,462 |
| test | 2025 | 6,498,976 |
| recent_test | 2026-01 至 2026-06 | 3,245,418 |

这些是候选样本池，不自动保证任意 booking 查询下的训练因果性。如果一个 2024 年
航班在 2023 年订票，就不能使用订票之后才出现的训练标签或校准结果。下游应在原有
train/validation 角色约束之外，再将训练和校准标签限制为按发布延迟已知的记录。
当前假设下，允许的最新历史航班日就是该查询的 `history_window_end`；一个固定模型
覆盖一组查询时，应取这组查询中最早的这个边界。这个限制不允许把 test 标签加入训练。
编码器、缺失值处理、调参和校准同样不能窥视之后的数据。数据管线不训练模型，训练
程序需要落实这层约束。

**已有质量检查与仍存在的边界。** 全量固定 travel-day 快照中，两端都找到合规
天气观测的航班占 98.82%；这是“观测匹配率”，不是每个天气字段都非空。降水和站点
气压在较新年份、尤其 2026 年缺失较多。阵风缺失也不能填成 0。逐年缺失率见
`data/reports/feature_missingness_by_year.csv`。280 个无效/歧义时间航班保留在审计数据，
默认加载器过滤；最早年份缺少完整历史窗口的行也默认过滤。

时间截断检查能保证没有将规则禁止的未来记录加入特征，但**现有来源不能证明每个
数据值当时的真实发布版本**：BTS 计划是事后归档，没有订票时的航班表修订快照；
LCD 历史观测可能后来订正；90 天和 15 分钟都是明确的可用性假设。严格重建真实
历史信息集需要带发布/接收时间和版本的航班计划、运行状态与气象数据源。

数据也不含订票价格、座位余量、旅客信息、当时航空公司公告、官方预警历史消息、
可靠的当时机尾/前序航班分配或未来天气预报。原 proposal 中的状态/官方预警 checklist
仍需要这些额外来源；目前可运行的非 ML 输入是历史频率和已观测天气规则。

自选 booking 的真实样例在 `data/processed/booking_query_example/`：三个航班分别在
起飞前 30 天、7 天、2 小时查询，共九行。可运行
`python scripts/validate_booking_queries.py` 重建并核对；检查报告在
`data/reports/booking_query_validation.json`。它独立从事实表重新计算历史统计，并
与已有 30 天/2 小时快照比较。单元测试另外覆盖未来结果/天气变动不改变当时输入、
时区、跨年、缺失历史和无效 booking time。
