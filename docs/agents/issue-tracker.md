# Issue tracker：本地 Markdown

本仓库的任务和规格都是 `.scratch/` 下的 Markdown 文件。本文中的路径都相对于仓库根目录 `code/ndvi_lombardy/`，不是项目根目录。

## 约定

- 每个功能一个目录：`.scratch/<feature-slug>/`
- 规格：`.scratch/<feature-slug>/spec.md`
- 任务：每个任务一个文件 `.scratch/<feature-slug>/issues/<NN>-<slug>.md`，从 `01` 编号，不要合并成一个文件
- 状态：写在任务文件开头附近的 `Status:` 行，取值见 `triage-labels.md`
- 评论和讨论记录：追加到文件末尾的 `## Comments` 下

## 技能要求 "publish to the issue tracker" 时

在 `.scratch/<feature-slug>/` 下新建文件，目录不存在就先创建。

## 技能要求 "fetch the relevant ticket" 时

读取用户给出的路径或编号对应的文件。

## Wayfinding（供 `/wayfinder` 使用）

- **Map**：`.scratch/<effort>/map.md`，包含 Notes / Decisions-so-far / Fog
- **子任务**：`.scratch/<effort>/issues/NN-<slug>.md`，从 `01` 编号，正文写要解决的问题；`Type:` 行为 `research`/`prototype`/`grilling`/`task`，`Status:` 行为 `claimed`/`resolved`
- **依赖**：开头附近写 `Blocked by: NN, NN`；列出的任务全部 `resolved` 后才算解除
- **Frontier**：未完成、未被阻塞、未认领的任务中，编号最小的优先
- **认领**：开始工作前先设 `Status: claimed` 并保存
- **完成**：在 `## Answer` 下写答案，设 `Status: resolved`，再把要点和链接追加到 `map.md` 的 Decisions-so-far
