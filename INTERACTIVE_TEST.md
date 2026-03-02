# 交互式测试指南

## 概述

`test_interactive.py` 是一个交互式测试脚本，用于：
1. 从 TXT 文件加载训练数据
2. 同时使用标准 LoRA 和 Doc-to-LoRA 进行训练
3. 保存训练后的适配器（adapter）
4. 手动加载训练后的模型进行对话测试
5. 对比两种方法的知识理解效果

## 快速开始

### 1. 训练并对比测试

使用默认的文档进行训练和对比：

```bash
source venv/bin/activate
python test_interactive.py --data-file training_data/document.txt --model-size 0.5B --epochs 3
```

使用自定义的深圳生活指南数据进行训练：

```bash
python test_interactive.py --data-file training_data/training_data.txt --model-size 0.5B --epochs 5
```

### 2. 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-file` | document.txt | 训练数据文件路径（TXT 格式） |
| `--model-size` | 1.5B | 模型大小 (0.5B/1.5B/3B/7B) |
| `--lora-rank` | 8 | LoRA 秩 |
| `--lora-alpha` | 16.0 | LoRA alpha 参数 |
| `--epochs` | 3 | 训练轮数 |
| `--batch-size` | 4 | 批次大小 |
| `--lr` | 2e-5 | 学习率 |
| `--max-length` | 256 | 最大序列长度 |

### 3. 训练完成后

训练完成后，脚本会：
- 保存两个适配器文件夹（`adapters_standard_xxx/` 和 `adapters_d2l_xxx/`）
- 显示训练对比结果
- 自动进入交互式对话测试（如果是在交互环境中）

你可以选择：
1. 与 Standard LoRA 对话
2. 与 Doc-to-LoRA 对话
3. 并排对比两种方法
4. 跳过对话

## 加载已训练的模型进行对话

### 与 Standard LoRA 对话

```bash
python test_interactive.py --chat --adapter-path adapters_standard_20260302_084023/
```

### 与 Doc-to-LoRA 对话

```bash
python test_interactive.py --chat --adapter-path adapters_d2l_20260302_084023/ --d2l --context-file training_data.txt
```

**注意**：使用 Doc-to-LoRA 时，建议提供 `--context-file` 参数，这样模型可以更好地理解上下文信息。

### 对话参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max-tokens` | 200 | 最大生成 token 数 |
| `--temperature` | 0.7 | 采样温度（越高越随机） |
| `--context-file` | None | D2L 的上下文文件 |

## 示例对话

### 使用深圳生活指南数据训练后

训练命令：
```bash
python test_interactive.py --data-file training_data.txt --model-size 0.5B --epochs 5
```

可以问的问题示例：
- 深圳的气候怎么样？
- 深圳有哪些旅游景点？
- 深圳的生活成本高吗？
- 深圳的支柱产业有哪些？
- 推荐一些深圳的美食

### 使用个人文档训练

你可以准备任何 TXT 文件作为训练数据，例如：
- 产品文档
- 知识库
- 个人笔记
- 技术文档

然后运行：
```bash
python test_interactive.py --data-file your_document.txt --model-size 0.5B --epochs 5
```

## 数据文件格式建议

为了获得最佳训练效果，建议：

1. **分段清晰**：使用空行分隔不同的段落或主题
2. **内容连贯**：每个段落应该围绕一个主题
3. **长度适中**：每段 100-500 字为宜
4. **信息丰富**：包含具体的事实、数据、描述

示例格式：
```
这是第一个主题的内容。
包含多个句子，描述一个完整的概念。

这是第二个主题的内容。
与第一个主题空行分隔。

这是第三个主题的内容。
```

## 训练输出说明

训练过程中会显示：
- 每个 epoch 的训练损失和评估损失
- 最佳模型的评估损失
- 两种方法的对比结果

训练完成后会保存：
- `adapters_standard_xxx/` - Standard LoRA 适配器
- `adapters_d2l_xxx/` - Doc-to-LoRA 适配器
- 每个文件夹包含 `config.json` 和 `adapter_weights.npz`

## 常见问题

### Q: 训练需要多长时间？
A: 取决于模型大小和数据量。使用 0.5B 模型，3 个 epoch，大约需要 3-5 分钟。

### Q: 哪种方法更好？
A: 这取决于具体任务。Doc-to-LoRA 在处理上下文相关的任务时通常表现更好。

### Q: 如何提高训练效果？
A: 
- 增加训练轮数（--epochs）
- 调整学习率（--lr）
- 使用更大的 LoRA 秩（--lora-rank）
- 准备更高质量的训练数据

### Q: 为什么训练损失是 NaN？
A: 这可能是因为学习率太高。尝试降低学习率（例如 `--lr 1e-5`）或减少批次大小。

### Q: 可以只训练一种方法吗？
A: 当前脚本会同时训练两种方法以便对比。如果只需要一种，可以修改 `train_and_compare` 函数。

## 完整示例

```bash
# 1. 使用深圳数据进行训练
python test_interactive.py --data-file training_data.txt --model-size 0.5B --epochs 5 --lr 2e-5

# 2. 训练完成后，与 Standard LoRA 对话
python test_interactive.py --chat --adapter-path adapters_standard_20260302_084023/

# 3. 与 Doc-to-LoRA 对话（带上下文）
python test_interactive.py --chat --adapter-path adapters_d2l_20260302_084023/ --d2l --context-file training_data.txt

# 4. 调整生成参数
python test_interactive.py --chat --adapter-path adapters_standard_20260302_084023/ --max-tokens 300 --temperature 0.8
```

## 下一步

训练和测试完成后，你可以：
1. 保存喜欢的适配器供以后使用
2. 尝试不同的训练参数
3. 使用更多样化的数据进行训练
4. 将适配器集成到你的应用中
