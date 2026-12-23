# Domain docs

单一上下文。本文中的路径相对于仓库根目录 `code/ndvi_lombardy/`。

## 开始前先读

- 项目根目录的 `CLAUDE.md`，尤其是「关键约定」
- `docs/` 下与任务相关的说明文档
- `GLOSSARY.md`：术语表
- `docs/adr/`：与任务相关的决策记录（ADR）

`GLOSSARY.md` 或 `docs/adr/` 不存在时直接继续，不用提醒，也不用建议创建。`/domain-modeling` 会在术语或决策确定时创建它们。

## 使用术语表的用词

任务标题、方案、假设和测试名中的概念，使用 `GLOSSARY.md` 里的叫法，不要换成它明确避免的同义词。术语表里没有的概念，先确认是否真的需要；确实缺的，留给 `/domain-modeling` 补充。

## 与 ADR 冲突时

明确指出，不要直接覆盖，例如：_与 ADR-0007 冲突，但值得重新讨论，因为……_
