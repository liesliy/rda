# RDA 发布流程

> 适用范围：从 `rda-repo/` 正式发布 `robot-data-audit` 到 PyPI，并同步创建 GitHub Release。  
> 流程原则：**版本人工拍板 → 脚本同步版本 → tag 触发 → CI 全量门禁 → 构建一次 → PyPI → GitHub Release**。  
> 本文件只描述流程；不执行任何 push/tag/upload。发布最终授权由项目所有者执行。

## 1. 责任边界

| 项 | 谁决定 / 谁执行 |
|---|---|
| 版本号 | 用户人工拍板；脚本不自动递增 |
| 版本字段同步 | `scripts/bump_version.py` 自动修改 4 个文件 |
| 发布触发 | 用户 push `vX.Y.Z` tag |
| 门禁与构建 | GitHub Actions 自动执行 |
| PyPI 上传 | GitHub Actions 通过 Trusted Publishing 执行 |
| GitHub Release | PyPI 成功后由 GitHub Actions 创建 |
| 最终授权与推送 | 用户执行 `git push` / `git tag` |

## 2. 一次性配置：PyPI OIDC / Trusted Publishing

目标：不在仓库、本机或 GitHub Secrets 中写入 PyPI token。

1. 登录 PyPI，进入项目 `robot-data-audit` 的管理页。
2. 找到 **Publishing** / **Trusted publishers**，新增一个 GitHub Actions trusted publisher。
3. 按下面填写：

| PyPI 字段 | 值 |
|---|---|
| PyPI project name | `robot-data-audit` |
| Owner | `liesliy` |
| Repository name | `rda` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

4. 在 GitHub 仓库 `liesliy/rda` 中新建 Environment：

```text
Settings → Environments → New environment → Name: pypi
```

5. 建议给 `pypi` environment 配置 required reviewers 或只允许必要分支/tag 使用。个人项目可暂不配 reviewer，但至少要确认只有你能推送 `v*` tag。
6. 不建议在 PyPI 或 GitHub 中创建长期 API token。当前 workflow 使用 `pypa/gh-action-pypi-publish@release/v1` + `id-token: write`，符合 PyPI Trusted Publishing 官方文档。

> NOT VERIFIED：PyPI / GitHub 平台侧实际配置不在本地仓库内，本流程只能给出应填字段；是否生效以首次 tag workflow 实际运行结果为准。

## 3. 一次性配置：GitHub tag 保护

发布由 tag 触发，因此 tag 本身就是发布开关。建议：

- 在 GitHub 仓库 Settings 中给 `v*` tag 加保护规则，限制只有项目所有者可创建。
- 不要允许任意贡献者或自动化流程创建 `v*.*.*` tag。
- 本地推送 tag 前，确认 `git remote -v` 指向 `liesliy/rda`，且 SSH key 可用。

当前仓库远端实测：

```text
origin  git@github-liesliy:liesliy/rda.git
```

## 4. 每次发版步骤

### 4.1 前置检查

```bash
cd <rda-repo>
git status --short
git branch --show-current
git log -1 --oneline
```

要求：

- 当前分支为 `main`
- 工作树干净，或只包含本次要发布的改动
- 不在别人的并行任务 dirty 工作树上发版
- 确认 `CHANGELOG.md` 的 `## Unreleased` 已写完整

### 4.2 人工拍板版本号

规则建议：

| 变更类型 | 版本 |
|---|---|
| bugfix / 文档 / 测试 / 小幅兼容修复 | `X.Y.Z+1` |
| 新增公开 API、报告 schema、判定语义变化 | `X.Y+1.0` |
| 破坏性接口或格式不兼容 | `X+1.0.0` |

脚本不会替你选择版本。

### 4.3 同步版本字段

先用 dry-run 看会改什么：

```bash
python scripts/bump_version.py 0.12.7 --dry-run
```

确认无误后执行：

```bash
python scripts/bump_version.py 0.12.7
```

脚本会修改：

```text
pyproject.toml        version = "0.12.7"
rda/__init__.py       __version__ = "0.12.7"
README_zh.md          **当前版本：v0.12.7**
CHANGELOG.md          ## Unreleased → 保留空节；新增 ## 0.12.7 - YYYY-MM-DD
```

说明：

- 日期默认取当天，可用 `--date YYYY-MM-DD` 指定。
- 脚本要求新版本严格大于当前版本。
- 脚本要求 4 个文件当前版本一致，否则拒绝执行。
- 脚本会移除被搬到 release heading 下的“版本号未 bump / 是否发版”临时说明。

### 4.4 本地门禁

用同一个解释器跑：

```bash
python -m pytest tests/test_invariant_guards.py -v --tb=short
python -m pytest tests/ -v --tb=short
python -m pytest tests/golden/ -v --tb=short
python -m pytest tests/test_version_consistency.py tests/test_changelog_order.py -v --tb=short
python -m pytest tests/test_release_workflow_guards.py -v --tb=short
python -m build --sdist --wheel --outdir dist
python -m twine check dist/*
```

本地全绿后再提交。

### 4.5 提交并推送 main

只 add 本次发布相关文件，不要混入无关 dirty 改动：

```bash
git add pyproject.toml rda/__init__.py README_zh.md CHANGELOG.md <其他本次发布文件>
git commit -m "chore(release): bump version to 0.12.7"
git push origin main
```

### 4.6 创建并推送 tag

```bash
git tag -a v0.12.7 -m "Release v0.12.7"
git push origin v0.12.7
```

推送 tag 后，GitHub Actions `release.yml` 自动执行：

```text
verify:
  - 校验 tag 版本 == pyproject == rda.__version__ == README_zh == CHANGELOG
  - invariant guards
  - 全量 pytest
  - golden 回归
  - version / changelog 守卫
  - Python 3.10 / 3.12 双矩阵

build:
  - 只构建一次 sdist + wheel
  - twine check
  - 闭源码泄漏检查
  - 生成 SHA256SUMS.txt 到 checksums/（不在 dist/ 内）
  - 断言 dist/ 只含 .whl 和 .tar.gz
  - 上传 dist 与 checksums 两个 artifacts

publish-pypi:
  - 只下载 dist artifact
  - 上传前再跑一次 twine check（兜底）
  - Trusted Publishing 上传 PyPI

github-release:
  - PyPI 成功后创建 GitHub Release
  - 从 dist + checksums 两个 artifact 上传 wheel / sdist / SHA256SUMS.txt
```

> **关键不变量（v0.12.7 事故后固化）**：PyPI 上传目录 `dist/` 只能含 `.whl` 和 `.tar.gz`。
> `pypa/gh-action-pypi-publish` 会用 twine 校验目录内**每个文件**，任何非发行文件
> （校验和、说明文件等）都会触发 `InvalidDistribution` 使发布失败。校验和必须放到
> `checksums/` 独立 artifact。此不变量由 `tests/test_release_workflow_guards.py`
> 在 CI 中守卫（现为 7 项，新增第 7 项 YAML 解析守卫，详见 §6.1）；改动 workflow 后必须跑该测试。

## 5. 发布后验证

```bash
python -m pip index versions robot-data-audit
python -m pip install robot-data-audit==0.12.7
python -c "import rda; print(rda.__version__)"
rda --version
```

同时检查：

- GitHub Release 页面存在，tag 为 `v0.12.7`
- Release assets 包含 `.whl`、`.tar.gz`、`SHA256SUMS.txt`
- PyPI 页面版本与 CHANGELOG 一致

## 6. 失败处理

| 阶段 | 现象 | 处理 |
|---|---|---|
| verify | 测试失败 | 不继续发布；修复 main 后重新打 tag。若 tag 还没成功发布，可由用户删除错误 tag 后重建 |
| build | 构建/泄漏检查失败 | 修 main 后重新打 tag；不要手工上传 |
| publish-pypi | `InvalidDistribution: Unknown distribution format: 'XXX'` | dist/ 混入了非发行文件（如 `SHA256SUMS.txt`）。确认该文件生成在 `checksums/` 而非 `dist/`；本地跑 `tests/test_release_workflow_guards.py` 后修 workflow、重打 tag（见 v0.12.7 事故） |
| publish-pypi | OIDC 配置错误 | 修 PyPI trusted publisher 或 GitHub `pypi` environment，再 rerun failed job |
| publish-pypi | PyPI 已有同名版本 | PyPI 版本不可覆盖；必须换下一个版本，不要再上传同版本 |
| github-release | GitHub Release 创建失败 | PyPI 通常已经成功；只 rerun `github-release` job，不要重跑 PyPI |

### 6.1 改了 workflow 之后怎么让它生效（v0.12.7 事故）

GitHub Actions 的 **re-run failed jobs 读取的是原 run 对应 commit 里的 workflow 文件**，
不是 main 上的最新版。因此：

- 只把 workflow 修复 push 到 main，再点 re-run → **修复不会生效**，会原样再失败一次。
- 要让 workflow 改动生效，必须让发布 tag 指向含修复的 commit：删除旧 tag（本地 + 远端）、
  在修复 commit 上重建 tag、重新 push tag 触发一次全新 run。
- 仅当 **PyPI 无该版本、GitHub Release 未创建** 时移动 tag 才安全（无外部占用）；
  若 PyPI 已上传成功则绝不能移动 tag，只能发下一个版本。
- 判断顺序：先查 `https://pypi.org/pypi/<package>/<version>/json` 和 GitHub Release API，
  确认无占用，再移动 tag。

这个规则同样适用于 `ci.yml` 等任何由 tag/特定 commit 触发的 workflow 调试。

配套守卫：`tests/test_release_workflow_guards.py` 现含 **7 项**，最后一项是 YAML 解析守卫——
用 PyYAML `safe_load` 解析整份 `release.yml`（不再只做纯文本特征匹配），v0.12.7 的 inline
heredoc 语法错误会在 CI 守卫阶段即失败；该项同时内置防漂移断言：`release.yml` 与 `ci.yml`
的 `pip install -e` 行都必须含 `[dev]`（PyYAML 由 `[dev]` extra 提供，`import yaml` 写在测试
函数内部）。因此改动任一 workflow 后，本地必须先跑该守卫测试（应 7 passed）。

## 7. 禁止事项

- 不把 PyPI token 写进仓库、本机文件、交接包或聊天记录。
- 不在 `main` push 时自动发布；只认 `v*.*.*` tag。
- 不让脚本自动选择版本号。
- 不在工作树 dirty 或并行任务改动混杂时发版。
- 不在 PyPI 成功后重传同名版本。
- 不把 `dist/`、`*.egg-info/`、`.pytest_cache/` 提交进 Git。
