# RDA (Robot Data Audit) — 机器人数据独立验收审计

[![PyPI](https://img.shields.io/pypi/v/robot-data-audit)](https://pypi.org/project/robot-data-audit/)
[![Python](https://img.shields.io/pypi/pyversions/robot-data-audit)](https://pypi.org/project/robot-data-audit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://static.pepy.tech/badge/robot-data-audit)](https://pepy.tech/project/robot-data-audit)
[![Downloads/month](https://static.pepy.tech/badge/robot-data-audit/month)](https://pepy.tech/project/robot-data-audit)
[![Tests](https://github.com/liesliy/rda/actions/workflows/ci.yml/badge.svg)](https://github.com/liesliy/rda/actions/workflows/ci.yml)

[![audit: lerobot/pusht](https://raw.githubusercontent.com/liesliy/rda/main/docs/examples/audit/badge_pusht.svg)](https://liesliy.github.io/rda/examples/audit/pusht.html) [![audit: AgiBotWorld2026 RL](https://raw.githubusercontent.com/liesliy/rda/main/docs/examples/audit/badge_agibot.svg)](https://liesliy.github.io/rda/examples/audit/agibot.html) · [全部锁定快照](https://liesliy.github.io/rda/examples/audit/)

> **机器人数据的独立质量评估。** 本地运行——数据不出你的机器。
>
> RDA 是诊断工具，不保证训练成功率提升。

RDA 审计机器人操作数据集（LeRobot 格式），对每一集给出四档判定——
**PASS / REVIEW / UNVERIFIABLE / EXCLUDE**——并附测量诊断。适合在验收供应商数据、开训、
或发布 benchmark 之前做一次独立检查。

其中 **UNVERIFIABLE 专指「该查但查不了」**：检查项对这一集适用，而它的输入在本地这份拷贝里
根本不存在（最常见的是视频没下载）。缺文件不等于数据有问题，但也绝不等于通过——
请换完整拷贝重跑，或用 `--continue-on-unverifiable` 显式记录这次豁免（报告会写
`verifiability_override: true`）。文件存在但损坏仍判 EXCLUDE。

**当前版本：v0.13.4** —— `pip install robot-data-audit`。

## ⭐ 支持 RDA

如果 RDA 帮你的机器人数据更靠谱，**给仓库点个 Star** —— 一键就能做到，也是帮我们成长最直接的方式。

<a href="https://github.com/liesliy/rda" target="_blank">
  <img src="https://img.shields.io/github/stars/liesliy/rda?style=social" alt="在 GitHub 上 Star RDA">
</a>

每个 Star 都在告诉我们方向没走偏。Bug 报告、功能建议和真实使用反馈就更有价值了——
点击[反馈表](https://github.com/liesliy/rda/issues/new?template=real-world-feedback.yml)
或运行 `rda feedback` 提交。

## 四层审计架构

每一集数据依次经过四层。核心设计原则：**只有 L1 硬性完整性检查能把一集判为
EXCLUDE，诊断性测量永远不会。** 这把"数据坏了"和"数据看着不寻常"分开，避免
观测性信号被误当成致命缺陷。

| 层级 | 职责 | 指标数 | 能否决定判定 |
|---|---|---|---|
| **L1 — 完整性门禁** | 确定性硬检查（缺失/NaN/限位/视频流/数值兜底） | 10 | ✅ PASS → EXCLUDE |
| **L2 — 轨迹诊断** | 观测性运动与视频异常 | 8 | ❌ 仅出 finding |
| **L3 — 数据集画像** | 训练数据效率与覆盖率 | 4 | ❌ 仅出 finding |
| **L4 — 数据集汇总** | 数据集级 P10/P50/P90 聚合 | — | 📊 仅报告 |

一集只有在 L1 硬检查失败时才 **EXCLUDE**；REVIEW/PASS 由 L1 状态决定，
L2/L3 只提供测量与 finding 供人工复核。RDA 负责测量与呈现——接受/拒收的
决定权在你。

## 安装

```bash
pip install robot-data-audit
```

可选依赖：

| 层级 | Extra | 解锁 |
|---|---|---|
| 核心（默认） | — | parquet 审计：完整性 + 时序/运动 + 数据集效用指标 |
| 视觉 | `[video]` 或 `pip install av` | 视频视觉指标（冻结/时间跨度一致性/流跨度·偏移·漂移/质量） |
| LeRobot | `[lerobot]` | 通过 lerobot 包加载 `.parquet` 数据集 |
| 网页面板 | `[ui]` | Streamlit 网页面板 |
| 全量 | `[all]` | 以上全部 |

**未安装 PyAV 时，视觉指标报"未审计"，绝不报"通过"**：JSON 报告顶层带
`skipped_by_missing_dep` 字段，CLI 会打印被跳过的检查清单，网页面板同样显示
"未审计 ≠ 通过"提示条。

## 快速开始

```bash
# 1. 审计数据集 —— 五层共 23 个指标，四档判定
#    默认：Fast Audit（除 visual_quality 外的所有指标）
rda audit /path/to/lerobot/dataset

# 2. 包含视觉质量分析
rda audit /path/to/lerobot/dataset --video-quality

# 3. 隐私/安全扫描（需可选依赖才有画面人脸检测）
pip install -U "robot-data-audit[pii]"
rda audit /path/to/lerobot/dataset --pii-video            # 文本面 + 采样帧人脸
rda audit /path/to/lerobot/dataset --pii-video --pii-strict   # 发现即判 EXCLUDE

# 4. 按目标模型类型给出优化建议
rda recommend /path/to/dataset --policy temporal   # 或 frame-wise

# 5. 可选的网页面板
rda ui
```

`rda audit` 完全离线，输出结构化 JSON 报告：逐集判定、每个指标的
measurement/finding，以及数据集级 `acceptance_summary`（P10/P50/P90 基线、
运行时离群值、未检查清单）。`rda recommend` 在本地完成全部指标计算，只把聚合
统计（<1 KB）发给规则 API——结果本地缓存可离线复用，私有部署可用
`RDA_API_URL` 指向自己的服务器。

**退出码**：`0` 无 EXCLUDE；`1` 执行出错；`2` 存在 EXCLUDE；`3` 审计完成但
**实际什么都没审到**（零集，或每集都没有可审计内容——不要当成通过）；
`4` 存在 UNVERIFIABLE（关键检查对这一集适用，但输入在本地这份拷贝里不存在）。
`4` 是**未完成**而不是失败：换完整拷贝重跑，或加 `--continue-on-unverifiable`
让它放行并保留 `verifiability_override: true` 痕迹。

**尾部截断的 Parquet 文件**：当 LeRobot 数据文件尾部截断损坏 Parquet footer 时，
加载器会从真实文件字节解析 Thrift Compact footer 前缀，逐次减少 RowGroup 重建
合法 footer，尽可能读出完好的真实数据页（不合成帧值）。只要读出了完好部分，
JSON 顶层 `loader_findings`、逐集 `_loader_truncation_guard`、文本
`Loader Integrity Warnings` 与 CLI stderr 会给出指向真实截断/帧丢失的
`PARQUET_TAIL_TRUNCATION`（`HARD_FAIL` / `EXCLUDE`）告警，而不是泛化的
"不支持方言"或"无可审计内容"；此时 `audit_effective=True`，CLI 按存在 EXCLUDE
返回 `2`。若完全读不出可审计内容，安全底线不变：`audit_effective=False`、
CLI 返回 `3`，绝不显示 PASS。

### 执行层级

视觉质量分析（`visual_quality`）需要逐帧解码，耗时显著高于其他指标。v0.9.4 引入
**分层执行模型**，让你灵活控制运行哪些指标：

| 模式 | 参数 | 运行范围 |
|---|---|---|
| **Fast Audit** | *（默认）* | 全部 23 个指标，**跳过** `visual_quality` |
| **Video Quality** | `--video-quality` | 全部 23 个指标，**含** `visual_quality` |
| **No Video** | `--no-video` | 除视频相关（9 项）外的所有指标 |
| **Video Only** | `--video-only` | 仅 9 项视频相关指标 |
| **Full Audit** | `--full` | 全部 23 个指标，含 `visual_quality` |

参数互斥。JSON 报告（schema v1.2）新增 `execution_tier` 字段和
`video_quality` 区块，说明是否执行了视觉质量分析及其原因。文本报告头部也会
展示当前层级和 visual_quality 跳过状态。

### 代码调用

```python
import numpy as np
from rda.io.schema import EpisodeData
from rda.audit.episode_audit import EpisodeAuditor

episode = EpisodeData(
    episode_index=0,
    num_frames=n_frames,
    timestamps=np.array(timestamps),          # 秒
    observation={"state": state_array},      # 形状 (T, DoF)
    action={"joint_pos": action_array},      # 形状 (T, DoF)
    meta={"fps": 10, "source": "my/dataset"},
)
result = EpisodeAuditor().audit(episode)
print(result.verdict)                        # PASS / REVIEW / UNVERIFIABLE / EXCLUDE
for name, metric in result.metrics.items():
    if metric.has_finding:
        print(name, metric.measurement)
```

## 23 个指标

**L1 — 完整性门禁（硬检查，可判 EXCLUDE）**
`missing_dropout` · `invalid_values`（NaN/Inf）· `schema_consistency` ·
`temporal_validity` · `joint_limit`（硬/软分离：确认越界 / 连续贴边卡边界 /
超跳变三类硬缺陷为 `EXCLUDE` 并带独立 `JOINT_LIMIT_HARD_*` reason code；
靠近边界但无硬缺陷时，仅在持续或重复受阻下产出非否决观测
`JOINT_LIMIT_SOFT_APPROACH`（`OBSERVATION`、`has_finding=False`、不改变
episode verdict），孤立或短时掠过不触发；`approach_threshold` /
`consecutive_frames` / `jump_multiplier` / `sustained_frames` /
`repeat_runs` / `min_run_frames` / `boundary_band_fraction` 均可配并在
`details` 回显实际值与来源；观测写入 JSON `soft_observations` 与文本
`Observations (non-veto)`）·
`numeric_sanity`（基础数值范围兜底检查：在 `invalid_values` 与 `joint_limit` 之间补充一层不依赖额外配置的粗略筛查，检测角度/力/力矩/速度等数值是否超出宽松物理上限，仅产生 WARNING 不影响判定）·
`video_frame_integrity` · `video_freeze` · `video_timestamp_alignment` ·
`video_stream_presence`

**L2 — 轨迹诊断（观测性，不判 EXCLUDE）**
`sensor_sync` · `sampling_jitter` · `velocity_acceleration` ·
`action_discontinuity`（基于 MAD 的突变检测）· `visual_quality` ⚡ ·
`video_stream_span_consistency` · `video_stream_temporal_offset` ·
`video_stream_temporal_drift` · `channel_freeze`（单通道相对冻结：仅当某一
state 通道连续 ≥ `sustained_frames`（默认 12）步读数平直、而同集其他通道
在同一窗口内多数步仍在运动、且该通道在本集其他位置有过运动时，才产出
`CHANNEL_FREEZE_RELATIVE` 非否决软观测，写入 JSON `soft_observations` 与文本
`Observations (non-veto)`；整集从未运动的通道不报；单集内无法区分传感器失效
与合法保持，因此永不改变 episode verdict）

> ⚡ `visual_quality` 需要逐帧解码，**默认不运行**（Fast Audit）。
> 需要时通过 `--video-quality` 或 `--full` 开启。

**L3 — 数据集画像（效率与覆盖）**
`idle_ratio`（两级阈值：30-bin 谷底 → 中位位移的 10%，另有 1e-6 下限兜底）·
`distribution` · `coverage` · `temporal_structure`

**L4 — 安全与隐私（`pii_scan`，v0.9.22+）**
检测三类**客观可复现的暴露证据**：文本面（meta / task 文本 / 特征名）中的
直接标识符——手机号、**带 GB 11643-1999 校验位复核的身份证号**、邮箱、MAC、
IPv4（仅公网地址记为暴露）；成对出现的精确经纬度特征；`--pii-video` 下视频
采样帧中的人脸（需 `pip install "robot-data-audit[pii]"`）。

> **默认 WARNING 级**：有发现只呈现（`has_finding=True`），**不判 EXCLUDE**。
> 一次误报的人脸不该静默丢掉一段可用示教数据；`--pii-strict` 才把它升为
> 本次运行的闸门。
> **不做**：车牌 OCR、语音生物特征、知情同意与授权链审查——既不零覆盖，也不替代这些。
> **报告不成泄漏通道**：发现项只有掩码片段 + SHA-256 指纹，任务文本回显前同样先脱敏。

指标还按**跨平台可移植性**分类（MVP Spec v0.2.0 §1.5）：Tier-1 通用
（`duration_sec`、`spike_count`、`effective_motion_ratio`，任意机器人可直接
比较）；Tier-2 可归一化（速度/加速度/加加速度/路径长度，需平台缩放）；
Tier-3 平台专属（关节限位、工作空间、力矩/力/触觉）。

## 真实数据集验证

**12 个本地数据集、4,959 集、同一套默认阈值、零调参**——完整表格见
[docs/benchmark.md](docs/benchmark.md)。

**四个热门 LeRobot 数据集实测（v0.12.3 重测）**——我们用 RDA 跑了
`lerobot/pusht`、`aloha_sim_transfer_cube_human`、`xarm_lift_medium` 和
`droid_100`（共 1,156 集，覆盖 2-DOF 仿真、14-DOF 双臂仿真、4-DOF 单臂和
7-DOF Franka）。全部通过 L1 完整性；但数据集画像差异显著——中位空闲帧占比
从 ALOHA 仿真的 **0.6%** 到 PushT 的 **81.1%**，双臂 ALOHA 仿真每集中位突变
30.5 次。所有数字都可直接用 PyPI 包复现（`pip install robot-data-audit`）。

> v0.12.3 修正了 `idle_ratio` 的回退阈值：未检出静止模态时不再用 `3 × MAD`
> （该值高于中位数，会把连续运动误判成"大部分时间没动"）。这四个数据集的
> 空闲率由 v0.9.4 的 20.8%~81.7% 修正为 0.6%~81.1%，差异见
> [docs/benchmark.md](docs/benchmark.md#v0123-re-measurement-idle-column-only)。

**lerobot/libero_10（v3.0）全量审计**——379 集、101,469 帧：所有适用的
完整性检查通过、0 个硬伤。**[查看报告 →](docs/benchmark_libero10.md)**

**盲测**——往 `lerobot/pusht` 里注入 50 个缺陷集（5 类缺陷，seed=42），
另留 156 集作对照。宽口径下 50 个全部命中，严格口径下 precision **1.000**
（对照组零误伤）。
**[查看盲测报告 →](https://liesliy.github.io/rda/examples/rda_report_pusht.html)**

**AgiBotWorld2026 实测**——对智元第三期数据集的第三方审计：仿真 5 个任务
全量 + 1 个真机 RL 包，共 1,112 集；4,448 项完整性检查 0 失败；RDA 动作
跳变信号与官方「人工接管」标记交叉验证，接管边界处 **3.1 倍富集**。零适配
直接跑通。**[查看案例报告 →](docs/examples/agibotworld2026.md)**

每次审计都可以渲染成可分享的单文件 HTML 报告和 README 徽章：

```bash
python tools/rda_render.py rda_report.json --html report.html --badge badge.svg
```

更多：[CLI 参考与指标表](docs/cli.md) · [实验记录](experiments/) · [真实使用反馈表](https://github.com/liesliy/rda/issues/new?template=real-world-feedback.yml)

## 治理保障

RDA 的指标 I/O 由核心参数规范锁定，每次变更都有语义不变量测试在 CI 中守护。
7 个不变量守护测试（INV-003 … INV-009）保护核心架构——例如"L2 诊断不得判
EXCLUDE"、"不得把推断当成测量上报"、"报告必须携带工具版本号"。完整测试套件
在每次推送时跨 Python 3.10–3.12 运行。

## 引用

```bibtex
@software{robot_data_audit,
  title = {Robot Data Audit: Quality Auditing for Robot Manipulation Datasets},
  author = {Niu Su Tech},
  year = {2026},
  url = {https://github.com/liesliy/rda}
}
```

MIT License.
