# video_timestamp_alignment

> **Layer**: Layer 1 - Data Integrity (hard check, NA without video)
> **Status**: 自研实现（无第三方代码） · RDA v0.7.0 provenance 记录


# 算法说明 — video_timestamp_alignment

VA-A：视频时间跨度 vs parquet 时间轴一致性。用 chunk 元数据 `(to_timestamp − from_timestamp)` 与 parquet 首末 timestamp 差求相对偏差；>10% 判 EXCLUDE（系统错位，按帧索引训练会静默采错时刻），2%–10% 记 REVIEW，以内 PASS。与 `video_frame_integrity`（帧数交叉核对）互补：后者抓"帧数对不上"，本指标抓"时间轴漂移但帧数恰好匹配"的情形。

**语义边界（2026-12-06，FIX-20261206-02）**：本指标**只比较时长跨度**（视频声明跨度 `to_timestamp − from_timestamp` vs parquet 首末时间戳差），**不验证时间对齐**（起始时刻对齐）：等时长、不同起点的视频流会判 PASS。起点偏移在 LeRobot 元数据中**不可核验**，因此实现不计算、不输出任何偏移数值：v3.0 的 `from_timestamp` 是分块视频文件内的相对偏移，不是 episode 起始时间（真实 `lerobot_folding` 前 60 集 × 3 相机实测 `to − from == num_frames/fps` 180/180、同集跨相机 `from` 最大差 805.067 s；2026-12-06）；v2.x loader 硬编码 `from_timestamp=0.0`（`rda/io/lerobot_loader.py:1226-1227`，读码结论，未实测）；MP4 容器无采集起始时钟。pass/review/exclude 结果的 `details["start_offset"]` 恒为 `{"verifiable": false, "reason": "video_start_clock_not_in_metadata", "note": "…"}`（范围标记，NA 结果不带）。报告中的 `"verifiability": "Verified"` 指跨度一致性检查已完成，不是「时间对齐已验证」。决策见 `project-knowledge/decisions/accepted/D-010-video-timestamp-alignment-span-only.md`。

