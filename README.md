# ViTA Eye State Classifier

ViTA 是一个用于眼部状态识别的三分类训练项目。模型输入眼部或非眼部图像，输出以下类别：

| Label | Class | 含义 |
| :-: | :- | :- |
| 0 | `closed` | 闭眼 |
| 1 | `open` | 睁眼 |
| 2 | `irrelevant` | 无关图像 |

当前默认模型使用 `convnext_tiny` 作为 backbone，输入图像统一 resize 到 `128 x 128`。训练方式是加载 ImageNet pretrained 权重，替换三分类分类头后，对 backbone 和 classifier head 一起 fine-tune。

## 项目结构

```text
.
├── configs/
│   ├── eye3_mixed_unknown_convnext_tiny_64_aug.yaml       # 默认 128x128 配置（文件名沿用）
│   ├── eye3_mixed_unknown_convnextv2_tiny_128.yaml
│   ├── eye3_mixed_unknown_swin_tiny_128.yaml
│   └── eye3_mixed_unknown_swinv2_tiny_window16_128.yaml
├── vita/
│   ├── benchmark.py      # 随机输入吞吐量测试，输出 FPS
│   ├── data.py           # ImageFolder-style 数据集读取与预处理
│   ├── eval.py           # PyTorch / ONNXRuntime ACC、confusion matrix、FPS 评测
│   ├── export_onnx.py    # 将 PyTorch checkpoint 导出为 ONNX
│   ├── models.py         # timm 模型构建
│   ├── train.py          # 训练、early stopping 与 checkpoint 保存
│   └── utils.py
├── requirements.txt
└── README.md
```

## 数据与权重

数据集和模型权重统一收录在同一个百度网盘分享中：


链接：[https://pan.baidu.com/s/19-YUw16QmxQQLUXYEQf8rg](https://pan.baidu.com/s/19-YUw16QmxQQLUXYEQf8rg)

提取码：`4tdg`


该分享同时包含项目所需的数据集和 ONNX 模型权重。

### 训练数据目录格式

训练脚本读取 ImageFolder 风格的数据目录。每个训练数据集根目录下需要包含 `train`、`val`、`test` 三个 split，每个 split 下包含类别目录：

```text
<dataset_root>/
├── manifest.csv
├── metadata.json
├── train/
│   ├── closed/
│   ├── open/
│   └── irrelevant/
├── val/
│   ├── closed/
│   ├── open/
│   └── irrelevant/
└── test/
    ├── closed/
    ├── open/
    └── irrelevant/
```

训练配置中的 `data.datasets[*].root` 应指向对应的数据集根目录。

## 环境准备

建议使用 Python 3.10+。GPU 训练时请先根据 CUDA 版本安装匹配的 PyTorch 和 torchvision。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

主要依赖：

```text
torch
torchvision
timm
PyYAML
tqdm
Pillow
numpy
onnx
onnxscript
onnxruntime
```

## 模型与训练策略

| Item | Setting |
| :- | :- |
| Backbone | `convnext_tiny` |
| Input size | `[B, 3, 128, 128]` |
| Initialization | ImageNet pretrained |
| Fine-tuning | backbone 和 classifier head 一起训练 |
| Optimizer | AdamW |
| LR | `5e-5` |
| Weight decay | `0.05` |
| Epochs | `40` |
| Warmup | `4` epochs |
| AMP | enabled on CUDA |
| Class weight | disabled |
| Selection metric | `mean_closed_open` |
| Early stopping | patience `8`, min delta `0.0005` |

`mean_closed_open` 的定义为：

```text
(closed_acc + open_acc) / 2
```

这个指标用于选择 `best.pt`，目的是让模型同时兼顾 `closed` 和 `open`，避免选择标准偏向单一类别。

## 数据增强

训练集使用随机增强，验证集和测试集只做确定性预处理。

默认配置的训练预处理流程：

```text
Resize((128, 128))
-> RandomRotation(±15°, p=0.5)
-> RandomHorizontalFlip(p=0.5)
-> class-specific color augmentation
-> ToTensor()
-> ImageNet mean/std normalize
```

当前增强策略：

| Class | 策略 |
| :- | :- |
| `closed` | 蓝紫偏色、随机灰度、低对比度/亮度/饱和度扰动 |
| `open` | 蓝紫偏色、随机灰度、低对比度/亮度/饱和度扰动 |
| `irrelevant` | 只使用全局旋转和水平翻转，不使用眼部类别增强 |

默认配置当前关闭 Gaussian blur、JPEG compression 和 Random Erasing；如需更强增强，
可直接在 YAML 中调整对应概率。

Val/Test 预处理流程：

```text
Resize((128, 128)) -> ToTensor() -> ImageNet mean/std normalize
```

## 配置文件

默认配置位于：

```text
configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml
```

关键字段：

```yaml
experiment_name: eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01

data:
  image_size: 128
  batch_size: 256
  eval_batch_size: 256
  train_augment:
    rotation_degrees: 15
    rotation_p: 0.50
    gaussian_blur_p: 0
    gaussian_blur_kernel_size: 7
    gaussian_blur_sigma: [0.1, 2.0]
    jpeg_compression_p: 0
    jpeg_quality: [25, 85]
    random_erasing_p: 0
    random_erasing_scale: [0.02, 0.12]
  datasets:
    - name: blink_dataset
      root: /path/to/blink_dataset
      class_map:
        closed: 0
        open: 1
        irrelevant: 2
    - name: badcase_case1
      root: /path/to/badcase/case1_dataset
      class_map:
        closed: 0
        open: 1
    - name: badcase_case2
      root: /path/to/badcase/case2_dataset
      class_map:
        closed: 0
        open: 1

model:
  name: convnext_tiny
  pretrained: true
  kwargs:
    drop_path_rate: 0.01

train:
  device: cuda
  epochs: 40
  warmup_epochs: 4
  lr: 0.00005
  weight_decay: 0.05
  class_weight: false
  report_dataset_metrics: true
  save_best_dataset_metrics: true
  selection_metric: mean_closed_open
  early_stopping_patience: 8
  early_stopping_min_delta: 0.0005
```

迁移到其他机器时，通常只需要修改 `data.datasets[*].root`。

## 训练

训练需要以 module 方式启动，因为脚本使用了包内相对导入：

```bash
python3 -m vita.train \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml
```

如需强制使用 CPU：

```bash
python3 -m vita.train \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  --device cpu
```

后台训练并保存日志：

```bash
mkdir -p outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01

nohup python3 -m vita.train \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  > outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/train.log 2>&1 &
```

查看日志：

```bash
tail -f outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/train.log
```

训练输出会保存在：

```text
outputs/<experiment_name>/
├── best.pt       # selection metric 最优 checkpoint
├── last.pt       # 最后一轮 checkpoint
├── config.json   # 本次训练使用的配置
├── metrics.csv   # 每轮总 train/val 及各数据集 loss、ACC、分类别 ACC 和耗时
└── best_dataset_metrics.json  # best.pt 在各数据集 train/val/test 上的最终指标
```



如果 early stopping 被触发，训练会提前结束，但 `best.pt` 仍然保存验证指标最优的 checkpoint。

## 导出 ONNX

训练完成后，可以将验证集表现最好的 `best.pt` 导出为 ONNX。导出脚本会同时生成 metadata JSON，记录类别名、输入输出节点名和推理前预处理参数。

```bash
mkdir -p exports

python3 -m vita.export_onnx \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  --checkpoint outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/best.pt \
  --output exports/eye_state_classification.onnx \
  --metadata-output exports/eye_state_classification.json \
  --device cpu \
  --opset 17
```

导出的 ONNX 模型输入输出约定如下：

| Item | Value |
| :- | :- |
| Input name | `images` |
| Input shape | `[B, 3, 128, 128]` |
| Output name | `logits` |
| Output shape | `[B, 3]` |
| Dynamic batch | 支持 |
| Precision | FP32 |

## 评测

### PyTorch checkpoint 评测

```bash
python3 -m vita.eval \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  --checkpoint outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/best.pt \
  --split test \
  --output outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/test_metrics.json
```

### ONNXRuntime 评测

使用通用评测入口并显式指定目录：

```bash
python3 -m vita.eval \
  --onnx exports/eye_state_classification.onnx \
  --metadata exports/eye_state_classification.json \
  --data-root /home/featurize/data/test \
  --split test \
  --batch-size 512 \
  --warmup-batches 5 \
  --output outputs/onnx_eval_metrics.json
```

`vita.eval` 的 `--data-root` 支持两种 ImageFolder 风格目录。

单个数据集：

```text
/path/to/eval_dataset/
├── closed/
├── open/
└── irrelevant/
```

或多个子数据集：

```text
/path/to/eval_dataset/
├── subset_a/
│   ├── closed/
│   ├── open/
│   └── irrelevant/
└── subset_b/
    ├── closed/
    ├── open/
    └── irrelevant/
```

评测 JSON 会包含以下核心字段：

- `accuracy`
- `per_class_accuracy`
- `confusion_matrix`
- `class_names`
- `num_samples`
- `total_seconds`
- `inference_seconds`
- `samples_per_second`
- `inference_samples_per_second`

如果输入目录包含多个子数据集，还会包含 `num_subsets` 和 `subsets`。

## 部署预处理约定

metadata JSON 示例：

```json
{
  "class_names": ["closed", "open", "irrelevant"],
  "input_name": "images",
  "output_name": "logits",
  "preprocess": {
    "resize": [128, 128],
    "interpolation": "bilinear",
    "antialias": true,
    "color_order": "RGB",
    "input_scale": 255.0,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
  }
}
```

部署时需要保证应用侧预处理与 metadata 中的 `resize`、`interpolation`、`color_order`、`input_scale`、`mean`、`std` 完全一致。类别顺序固定为：

```text
0 -> closed
1 -> open
2 -> irrelevant
```

## 测试 FPS

FPS 指每秒可评测多少张图像。为了让结果更稳定，建议保证 `batch_size * steps >= 10`，并在固定硬件、固定线程数下比较。

GPU 吞吐量：

```bash
python3 -m vita.benchmark \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  --checkpoint outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/best.pt \
  --device cuda \
  --batch-size 1 \
  --warmup 20 \
  --steps 100 \
  --output outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/benchmark_cuda.json
```

CPU 吞吐量：

```bash
python3 -m vita.benchmark \
  --config configs/eye3_mixed_unknown_convnext_tiny_64_aug.yaml \
  --checkpoint outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/best.pt \
  --device cpu \
  --batch-size 1 \
  --warmup 20 \
  --steps 100 \
  --threads 16 \
  --output outputs/eye3_mixed_plus_eye_dataset_plus_badcase_convnext_tiny_128_drop_path_01/benchmark_cpu.json
```

## 致谢

感谢 [@Yangquan-is](https://github.com/Yangquan-is) 为 ViTA 项目做出的贡献！
