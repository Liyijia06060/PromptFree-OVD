# PromptFree-OVD

**Training-Free and Prompt-Free Open-Vocabulary Detection via Lexical Retrieval and Hallucination-Aware Gating**

[English](README.md) · [方法](docs/method.md) · [实验](docs/experiments.md) · [复现](docs/reproduction.md) · [验证方法](docs/verification.md)

PromptFree-OVD 无需用户提供类别列表即可为图像中的目标命名。冻结 YOLO 生成候选区域，冻结 CLIP 从离线词表检索并匹配词汇，幻觉感知门控（HAG）筛选缺少支持的检测。输出包括自由标签、边界框、置信度及诊断证据；基准类别映射位于独立评估阶段。

**Training-free** 指不进行下游训练或微调，YOLO 和 CLIP 本身经过预训练。**Prompt-free** 指推理时无需用户文本查询，方法仍使用离线词表和通用文本模板。

## 方法

- 从固定的 2260 词、768 维通用词汇索引进行图像级 FAISS 检索。
- 尺度感知 ROI 裁剪和极小目标细化增强区域 CLIP 特征。
- HAG 结合开放词汇优势度、COCO80 可靠性原型和检测器/CLIP 一致性；COCO80 用于辅助门控，最终命名来自所选开放词表。
- 负原型、分数阈值、类别无关 NMS 和输出预算控制缺少依据的预测。

```mermaid
flowchart LR
 I[图像] --> Y[冻结 YOLO 候选框]
 I --> G[冻结 CLIP 全局特征]
 L[离线词表和 FAISS] --> C[候选词汇]
 G --> C
 Y --> R[尺度感知 ROI 和极小目标细化]
 R --> E[冻结 CLIP 区域特征]
 C --> N[开放词汇命名]
 E --> N
 E --> P[COCO80 可靠性和一致性]
 N --> H[HAG 和负原型证据]
 P --> H
 H --> F[乘积分数、NMS 和输出上限]
 F --> O[自由标签检测]
 O -. 仅评估 .-> M[类别映射和官方 AP]
```

实现保留历史计算方式：最终分数为 CLIP 首选词概率乘以检测器置信度；`score_mode` 改变门控支持分数。校准和部分论文公式与所提供源码存在差异，详见[方法实现](docs/method.md)及[兼容说明](docs/compatibility_notes.md)。

## 安装

包支持 Python 3.10+；本地验证使用 Windows/Python 3.12。GPU 推理需安装适合硬件的 PyTorch/CUDA，轻量测试不需要权重。

```console
python -m venv .venv
```

PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活，Bash 使用 `source .venv/bin/activate`，然后执行：

```console
python -m pip install -e ".[dev,evaluation]"
python -m pytest -q --basetemp .pytest-tmp
python -m pip install -e ".[inference]"
```

另行安装官方 [YOLOv10 实现](https://github.com/THU-MIG/yolov10)及其依赖，不能假定任意新版 Ultralytics 都兼容历史权重。CPU FAISS 即可运行，GPU FAISS 为可选项。[安装及模型准备](docs/reproduction.md)给出具体操作和已验证版本。

## 模型、词表和数据

复制 `configs/paths.example.yaml` 为 `configs/paths.local.yaml`，填写资源路径。默认通用词表随仓库或安装后的资源目录解析，其他相对路径基于命令执行目录；本地配置由 Git 忽略。

| 资源 | 准备方式 |
|---|---|
| YOLOv10n/s 或 YOLOv8n | 官方可信权重及兼容实现，见[模型准备](docs/reproduction.md) |
| CLIP ViT-L/14@336 | 通过 [OpenCLIP](https://github.com/mlfoundations/open_clip) 获取 OpenAI 权重并配置本地文件 |
| 原始通用词表 | 已包含于 `assets/lexicons/default`：原始 `vocab.txt`、`T.npy`、`index.faiss` 及 SHA256 清单 |
| LVIS 词表 | 独立的 1203 类适配资源，不属于固定通用词表协议 |
| 自定义或 COCO80 词表 | 从明确词表构建，不等同于论文原始词表 |
| 评估数据 | 官方 [COCO](https://cocodataset.org/#download)、[LVIS](https://www.lvisdataset.org/) 或有来源记录的转换数据 |

原始 2260 词通用词表已原样包含在仓库和发行包中，主协议无需额外下载词表。YOLO/CLIP 权重和评估数据仍需准备；独立的 LVIS 适配词表未包含。详见[词表准备](docs/lexicons.md)与[数据集协议](docs/datasets.md)。

## 快速开始

```console
python -m promptfree_ovd.cli --help
python -m promptfree_ovd.cli list
python -m promptfree_ovd.cli show C1
python -m promptfree_ovd.cli doctor
python -m promptfree_ovd.cli check-assets
python -m promptfree_ovd.cli run C1 --dry-run
```

`doctor` 报告依赖和文件是否可用，成功退出表示诊断完成。`check-assets` 需要 FAISS，检查词表数量、维度、归一化与索引顺序；`--all` 还检查可选 LVIS 词表。列举配置和 dry-run 不需要模型文件。

## 推理和可视化

将下列图片路径替换为自己的文件。单图和递归目录推理均无需标注或类别列表：

```console
python -m promptfree_ovd.cli predict --image images/example.jpg --config C1
python -m promptfree_ovd.cli predict --images images --config C1
python -m promptfree_ovd.cli proposals --images images --config C1 --output outputs/proposals.json
```

每次推理打印独立结果目录。`open_words.json` 保存 xywh 框、标签、分数及门控诊断字段；`images.json` 对应图像 ID。`proposals` 仅加载 YOLO，导出词汇匹配之前的原始候选框。

```console
python -m promptfree_ovd.cli visualize --run outputs/C1/RUN_DIRECTORY --image-id 0 --output outputs/detection.png
```

根据真实运行清单替换 `RUN_DIRECTORY` 和图像 ID。可视化忠实绘制存储预测，包括误检；仓库不提供伪造的预测示例。

## 评估和实验

```console
python -m promptfree_ovd.cli run B0 --set runtime.limit=3
python -m promptfree_ovd.cli run C1 --set runtime.limit=3
python -m promptfree_ovd.cli run A3 --set runtime.limit=3
python -m promptfree_ovd.cli sweep A12 --dry-run
python -m promptfree_ovd.cli sweep A13 --dry-run
python -m promptfree_ovd.cli results C1
python -m promptfree_ovd.cli compare B0 C1 --csv outputs/comparison.csv
```

移除 `runtime.limit` 即评估完整配置数据集。47 个入口覆盖 B0–B5/C1、C0、A1–A13 及变体、M0–M3、三种骨干和跨数据集协议。A9/A11c 为 C1 默认设置；M0/M1/M2 可复用匹配的 C1 输出，M3 使用受限词表重新推理。独立推理、映射、评估及恢复命令见[实验文档](docs/experiments.md)。

COCO 使用官方 COCO API，LVIS 使用官方 LVISEval 及 APr/APc/APf。VOC/KITTI 配置采用已有 COCO80 转换，不等同于原生官方评测。COCO-O 六域与 COCO-C 不同；COCO-C 需另行准备数据。

`HOR=HAL/Pred`，`FPPI=HAL/评估图像数` 是 IoU 0.5 下的几何诊断，区别于官方 AP 匹配。报告区分映射后预测与原始开放词汇输出。[指标定义](docs/hallucination_metrics.md)。

## 实验公开状态与复现限制

论文尚未正式发表，具体实验成绩暂不公开。仓库提供算法实现、实验配置与评价流程，不报告基准成绩，也不宣称已完成整篇论文的复现。

原始通用词表已包含在仓库中。精确复现仍需要匹配的模型权重、依赖版本和数据集协议。历史运行来源尚未与论文完全对应；COCO-C 资源及 VOC/KITTI 转换来源仍不完整。固定通用词表和 LVIS 适配词表属于不同实验协议。

[验证方法](docs/verification.md)介绍配置检查、合成数据单元测试及固定候选框对照。小样本执行和共享候选框对照不等于完整数据集复现。Linux、远程 CI 和多 GPU 执行仍未经验证；托管运行器为单进程。

## 引用与许可证

引用信息待作者确认；不声明 DOI 或发表状态。

```bibtex
@misc{promptfreeovd,
  title = {Training-Free and Prompt-Free Open-Vocabulary Detection via Lexical Retrieval and Hallucination-Aware Gating},
  note = {Manuscript; bibliographic metadata pending author confirmation}
}
```

项目许可证尚未授予，公开发布需要权利人批准，见[授权状态](LICENSE_STATUS.md)。YOLOv10/Ultralytics、CLIP/OpenCLIP、FAISS、PyTorch、COCO/LVIS API、权重和数据集适用各自条款。仓库不分发模型权重、数据集图片或私人论文。
