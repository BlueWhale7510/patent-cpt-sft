# 专利大模型 Continued Pretraining（CPT）项目 PRD

## 项目名称

Patent Continued Pretraining（Patent-CPT）

---

# 一、项目背景

公司计划构建专利领域大模型。

当前方案采用 **Continued Pretraining（CPT）**，利用公开专利说明书继续训练 Qwen 多模态 Base 模型，使模型学习专利领域语言、术语、表达方式及技术知识。

本阶段目标不是追求最终效果，而是：

* 跑通完整训练流程
* 验证数据处理方案
* 验证训练代码
* 验证评估代码
* 尽早发现整个 Pipeline 存在的问题

待流程稳定后，再扩大数据规模并加入图片、多模态训练及 SFT。

---

# 二、当前项目进展

## 已完成

### 1）模型下载

模型：

```
Qwen2.5-VL-3B Base
```

采用多模态 Base 模型。

虽然当前仅训练文本，但后续能够无缝加入图片继续训练。

---

### 2）环境部署

服务器：

Ubuntu + CUDA

已安装：

* Python
* PyTorch
* Transformers
* Llama-Factory
* PEFT
* DeepSpeed（可选）
* Accelerate
* FlashAttention（可选）

能够正常启动 Llama-Factory。

---

### 3）专利数据采集

已完成：

* 专利下载
* XML解析
* 字段提取

当前输出格式：

```json
{
    "text":"......"
}
```

每行为一条专利。

当前数据规模：

约1000条 Demo 数据。

后续预计扩展到：

几十万 ~ 数百万条专利。

---

# 三、项目目录规划

```
Patent-CPT/
│
├── models/
│   └── outputs/
│
├── datasets/
│   │
│   ├── train/
│   │
│   ├── eval/
│   │
│   └── test/
│
├── scripts/
│
│   preprocess/
│
│   train/
│
│   evaluate/
│
├── configs/
│
├── logs/
│
├── outputs/
│
└── README.md
```

---

# 四、下一阶段开发任务

## Task 1：文本清洗（最高优先级）

输入：

```
datasets/parsed/*.jsonl
```

输出：

```
datasets/processed/*.jsonl
```

处理内容：

### 去除无意义空白

例如：

```
多个空格

连续空行

TAB

非法字符
```

统一处理。

---

### Unicode标准化

统一：

```
全角

半角

特殊空格

不可见字符
```

---

### 标点统一

例如：

```
，，，
。。。

！！！

……
```

规范。

---

### 删除明显乱码

例如：

```
□□□□□

乱码字符

HTML残留

XML残留
```

---

### 保留专业格式

不能删除：

```
μm

℃

wt%

%

SiO2

Al2O3

Fe3O4

DNA

RNA
```

---

输出仍保持：

```json
{
    "text":"..."
}
```

---

## Task 2：长文本切片（最高优先级）

由于：

```
Qwen Context：

32768

训练：

4096
8192
```

因此需要切片。

原则：

按 Token 数切。

建议：

```
chunk_size：

2048

overlap：

200~300 Token
```

避免一句话被截断。

输出：

```json
{
    "text":"chunk1"
}

{
    "text":"chunk2"
}
```

一篇专利可能变成：

```
8

12

20

40
```

多个训练样本。

---

## Task 3：训练集划分

建议比例：

```
Train：

95%

Eval：

5%
```

例如：

```
1000

↓

950

50
```

分别保存：

```
train.jsonl

eval.jsonl
```

后续百万数据无需修改脚本。

---

## Task 4：数据统计

生成：

```
dataset_report.json
```

包括：

```
样本数

平均Token

最大Token

最小Token

中位数

95%长度

99%长度
```

方便后续决定：

```
max_length

batch_size
```

---

# 五、模型训练

采用：

```
Llama-Factory
```

训练方式：

```
QLoRA
```

训练目标：

```
Continued Pretraining
```

数据格式：

```json
{
    "text":"..."
}
```

无需任何标签。

---

# 六、模型评估

训练结束后：

比较：

Base

↓

CPT

使用：

```
Perplexity（PPL）
```

评估。

评估集：

```
datasets/eval/eval.jsonl
```

输出：

```
Base Loss

Base PPL

CPT Loss

CPT PPL

下降百分比
```

同时记录：

```
GPU

时间

训练参数

Checkpoint
```

方便复现实验。

---

# 七、后续规划

当前阶段：

✅ 文本 CPT

↓

第二阶段：

加入图片

```
image

text
```

形成多模态 CPT。

↓

第三阶段：

SFT

采用：

```
image

question

answer
```

训练模型。

↓

第四阶段：

RLHF（如需要）

进一步优化模型回答质量。

---

# 八、当前开发优先级

| 优先级 | 任务                | 状态        |
| --- | ----------------- | --------- |
| P0  | 文本清洗              | 待开发       |
| P0  | Token切片           | 待开发       |
| P0  | Train/Eval划分      | 待开发       |
| P1  | Dataset统计         | 待开发       |
| P1  | Llama-Factory训练脚本 | 待开发       |
| P1  | PPL评估脚本           | 已完成初版，待优化 |
| P2  | Loss曲线可视化         | 待开发       |
| P2  | Checkpoint自动评估    | 待开发       |
| P3  | 多模态CPT            | 后续版本      |
| P3  | SFT数据制作           | 后续版本      |
| P3  | RLHF              | 后续版本      |

---

# 九、开发原则

1. **优先跑通完整流程，再追求效果。**
2. 所有脚本支持从 1 千条扩展到百万级数据，无需重写。
3. 数据处理模块化（清洗、切片、划分、统计彼此独立）。
4. 训练脚本、评估脚本、预处理脚本均支持命令行参数配置。
5. 所有实验记录训练配置、数据版本和模型版本，保证可复现。
6. 当前仅训练文本，但整个工程始终围绕多模态模型设计，为后续图片训练预留接口。
