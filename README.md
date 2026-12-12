# AppWorld 上验证实验设置

以 ScholarEvolve 的 **Initial Harness** 为基础，使用 **Qwen3.5-27B** 在三张 GPU 上评测 **AppWorld `0.1.3.post1`** 和 **数据 `0.1.0`**。实验按 **10% 抽样 → 30% 抽样 → 全量** 顺序运行，每道正式测试题接受一份结果。 [ScholarEvolve 论文](https://arxiv.org/html/2609.40169v1) · [官方代码固定版本](https://github.com/UCSB-NLP-Chang/ScholarEvolve/tree/3ff3c73ac4849f0693a11e64a27e4048f5743bb7)

## AppWorld 任务介绍

一个场景（scenario）包含同一任务模板的 3 个变体。变体可改变任务指令里的参数和初始数据库状态。抽样时以场景为单位，每个选中场景的 3 道变体全部执行。正式测试前先从 Dev 的不同场景选 2 题，分别完成 CPU 模拟验证和真实模型冒烟检查。

| 阶段 | Test-Normal | Test-Challenge | 累计题数 | 本阶段新增 |
| --- | ---: | ---: | ---: | ---: |
| 10% 分场景抽样 | 18 题 / 6 组 | 42 题 / 14 组 | 60 | 60 |
| 30% 分场景抽样 | 54 题 / 18 组 | 126 题 / 42 组 | 180 | 120 |
| **全量实验** | **168 题 / 56 组** | **417 题 / 139 组** | **585** | **405** |

两次抽样沿用 Qwen3.6 对照实验的固定题号。每阶段先验收并写入结果，下一阶段复用**本次 Qwen3.5 实验**已经验收的题目。全量阶段先补跑 Normal 的 114 题，再补跑 Challenge 的 291 题。 [固定题号](legacy-inputs/historical-plan.json)

每道题独立初始化 AppWorld，环境随机种子为 `100`。首次模型请求包含 AppWorld 最小提示词和当前任务指令。Agent 每轮生成 Python 代码，Runner 执行后把模型可见回复和环境反馈追加到历史，下一轮发送截至当时的完整可见历史。工具接口、上下文管理、技能、记忆和工作流使用 Initial Harness 的默认实现。任务内 Python 变量和世界状态持续到该题结束。

## 指标

- **TGC（Task Goal Completion）** 为成功题数占该测试集题数的比例。AppWorld 原生评估器根据每题的结束状态判分。
- **SGC（Scenario Goal Completion）** 为 3 个变体全部成功的场景占该测试集完整场景的比例。

每次模型调用设置 `request_timeout=1200` 秒。OpenAI SDK `3.65.0` 对符合条件的 HTTP 失败最多重试 2 次。每个基础设施错误任务最多整题重跑 2 次，每次尝试在步骤开始前检查 90 分钟截止时间。若重试耗尽后的最终错误是模型请求 `APITimeoutError`，本实验计该题失败，并保留原始错误记录。这项规则沿用此前的修复版。 [官方 Runner](https://github.com/UCSB-NLP-Chang/ScholarEvolve/blob/3ff3c73ac4849f0693a11e64a27e4048f5743bb7/scholarevolve/envs/appworld/runner.py) · [超时计分实现](https://github.com/Blisslove186/scholarevolve-appworld-qwen36/blob/1aa868ab051df5acea78d53113de6b55c7fcb889/repair/rerun_appworld.py#L132-L193)

## 与原论文对比

| 项目 | 原论文或作者公开归档 | 当前实验 |
| --- | --- | --- |
| 基线 | AppWorld Initial Harness | 默认组件与完整可见历史的 Python ReAct |
| 骨干 | Qwen3.5-27B | Qwen3.5-27B BF16，固定官方权重 `fc05daec` |
| AppWorld | 作者公开 Evolved 轨迹的版本标记为代码 `0.1.3.post1`、数据 `0.1.0` | 代码 `0.1.3.post1`、数据 `0.1.0` |
| 并行和推理服务 | vLLM `0.27.1`，`TP=4` | vLLM `0.27.1+cu129`，三卡 `TP=1、PP=3`，原运行使用 GPU 1、6、7 |
| 生成配置 | 温度 0，开启 thinking，单次最多 65,536 个生成 token | 温度 0，显式开启 thinking，使用 Qwen3.5 聊天模板，单次最多 65,536 个生成 token，服务窗口 262,144 token |
| 每题步数上限 | 100 个环境步 | 100 个环境步，正式评测并发 8 |
| 评测规模与轮次 | 全量 585 题，3 轮独立评测，报告均值和标准差 | 固定抽样 60 题、扩样至 180 题、接续至全量 585 题，每题接受一份结果 |

论文配置见附录 A.1。作者公开归档用于核对版本标记，模型从 Hugging Face 的固定提交取得。 [论文附录 A.1](https://arxiv.org/html/2609.40169v1#A1.SS1) · [作者轨迹归档](https://github.com/UCSB-NLP-Chang/ScholarEvolve/tree/3ff3c73ac4849f0693a11e64a27e4048f5743bb7/results/appworld/trajectories) · [模型固定版本](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654)

## 不确定的地方

1. 论文明确给出 Telecom 的 262,144-token 服务窗口。作者 AppWorld Initial Harness 跑分所用的窗口和权重提交仍未公开确认。
2. 历史由过去的可见回答和环境反馈构成。实验客户端随请求发送 `preserve_thinking=false`，Qwen3.5 使用自身的模板逻辑处理历史推理内容。作者实际执行时的跨轮推理保留设置仍待确认。
3. 公开 Runner 可以核对请求超时和整题重跑的默认值。作者生成论文分数时的有效 SDK 版本和运行时覆盖值仍待确认。

## 代码更新说明

本仓库发布固定题号、旧版 AppWorld 依赖、三卡启动器、阶段验收、TGC／SGC 汇总及轨迹落盘代码。公开版将机器相关的准备步骤改为可配置的 Docker 和本地路径，同时保留模型、场景集合、交互流程与评分设置。

## 复现与输出

运行环境为 Linux x86-64、Docker、NVIDIA Container Toolkit 和三张支持 BF16 的 GPU。宿主机需要 Python 3.10 或以上、Git 和 curl。容器内的依赖清单固定 vLLM `0.27.1+cu129`、PyTorch `2.13.0+cu129` 及旧版 AppWorld 所需的 Python 包。代码准备脚本获取固定提交的 ScholarEvolve 源码及此前公开的实验辅助代码。 [vLLM 依赖清单](vllm-freeze.txt) · [AppWorld 依赖清单](legacy-appworld-freeze.txt)

`PROJECT` 用于存放可写的环境、数据和运行文件，可设为自己的数据盘路径。`--prepare` 下载并核验固定模型和数据、构建依赖环境。`--check` 通过两道 Dev 模拟请求检查流程，不占用 GPU。`--wait` 等待指定 GPU 可用，启动后先跑真实模型冒烟，再按三阶段顺序执行测试。

```bash
git clone https://github.com/Blisslove186/scholarevolve-appworld-qwen35-legacy.git
cd scholarevolve-appworld-qwen35-legacy

PROJECT="$PWD/runtime"
MODEL_DIR="$PROJECT/models/Qwen3.5-27B-fc05daec"
IMAGE_ID=sha256:43e6802c38a508fb7fb61b2733b7617550d221d03f97e0f6ebc8fc858dafc467

docker pull nvcr.io/nvidia/pytorch@sha256:d1eac6220dd98ef5870b1a76673cfb6f84451135a6d8a174cb92258a6bf4576d
bash prepare_and_launch.sh "$PROJECT" "$MODEL_DIR" "$IMAGE_ID" --prepare
bash prepare_and_launch.sh "$PROJECT" "$MODEL_DIR" "$IMAGE_ID" --check
bash prepare_and_launch.sh "$PROJECT" "$MODEL_DIR" "$IMAGE_ID" --wait --gpus 1 6 7
```

已有完整权重时，可以指定其目录。`python3 prepare_model.py --model-dir "$MODEL_DIR" --verify-only` 可离线核验该目录中的模型文件。原始数据由 AppWorld 历史版本的下载地址提供。 [模型文件校验表](legacy-inputs/model-manifest.json) · [AppWorld `0.1.0` 数据包](https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle)

阶段报告写入 `$PROJECT/runs/legacy180/` 下的 `sample10/results.json`、`sample30/results.json`、`full585/results.json`。同目录保存评测运行日志、逐题轨迹、AppWorld 终态及阶段验收记录。下一阶段读取已验收的结果，以固定题号计算补跑集合。
