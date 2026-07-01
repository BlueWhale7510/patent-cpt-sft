# 专利 SFT Mock 数据集

格式：Alpaca JSONL，每行一条 JSON。

字段：
- task_type
- instruction
- input
- output

文件：
- patent_sft_mock_300.jsonl：完整 300 条
- train.jsonl：训练集 240 条
- val.jsonl：验证集 30 条
- test.jsonl：测试集 30 条

划分比例：80% / 10% / 10%

说明：
该数据为 mock 数据，用于跑通微调流程，不建议直接作为正式业务训练数据。
