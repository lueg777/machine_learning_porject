# 数据说明

本目录包含 UCI Machine Learning Repository 的 **Bank Marketing** 数据集（旧版 `bank-full.csv`）。

## 文件

- `raw/bank-full.csv`：45,211 行、17 列，按时间排序（2008 年 5 月—2010 年 11 月）。本项目的主数据。
- `raw/bank.csv`：10% 随机抽样版本，仅作为来源核对，不参与建模。
- `raw/bank-names.txt`：UCI 提供的字段说明。

## 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| age | 数值 | 年龄 |
| job | 类别 | 职业 |
| marital | 类别 | 婚姻状况 |
| education | 类别 | 教育程度 |
| default | 类别 | 是否信用违约 |
| balance | 数值 | 年均余额（欧元） |
| housing | 类别 | 是否有住房贷款 |
| loan | 类别 | 是否有个人贷款 |
| contact | 类别 | 联系渠道 |
| day | 数值 | 最近一次联系的日期（月内） |
| month | 类别 | 最近一次联系的月份 |
| duration | 数值 | 最近一次通话时长（秒）；**通话后才知道，本项目不用于预叫号建模** |
| campaign | 数值 | 本轮营销中联系次数（含本次） |
| pdays | 数值 | 距上次营销联系的天数；-1 表示此前未联系 |
| previous | 数值 | 本轮之前的历史联系次数 |
| poutcome | 类别 | 上次营销结果 |
| y | 二分类 | 是否认购定期存款（yes/no） |

## 来源与引用

- Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
- UCI Machine Learning Repository: Bank Marketing. https://archive.ics.uci.edu/dataset/222/bank+marketing
- UCI 数据集 DOI：https://doi.org/10.24432/C5K306

## 许可

UCI Bank Marketing 数据集采用 **Creative Commons Attribution 4.0 International (CC BY 4.0)** 许可：
https://creativecommons.org/licenses/by/4.0/legalcode

再分发或改编时请保留上述署名与许可说明。本仓库保留原始数据仅用于课程项目复现。
