# 交通预测静态站点

本站使用 Astro 构建双语静态页面，Pagefind 生成全站搜索索引，ECharts 绘制趋势图。站点构建只读取仓库里的内容。项目决策与历史记录见 [docs/evolution](../docs/evolution/)。

## 本地验证

使用 Python 3.12（`python3`）、Node.js 22.23.4 或更高版本，以及 [package.json](package.json) 指定的 pnpm 版本。站点重算年度标题词频只用 Python 标准库。在仓库根目录执行以下命令。

```sh
cd site
pnpm install --frozen-lockfile
pnpm check
pnpm build
pnpm exec playwright install chromium --only-shell
pnpm test
```

已有 Chromium 或 Chrome 时，可以跳过浏览器安装步骤，执行 `CHROMIUM_PATH=/path/to/chrome pnpm test`。Linux 环境若缺少系统依赖，可用 `pnpm exec playwright install --with-deps chromium --only-shell`。测试通过 Playwright 从 `dist/` 拦截并返回文件，无需启动服务器或访问线上站点。

| 命令 | 作用 |
| --- | --- |
| `pnpm dev` / `pnpm start` | 准备数据并启动开发环境。修改仓库根目录数据后重新执行 `pnpm data`。 |
| `pnpm data` / `pnpm sync-data` | 生成本地数据。后者强制重写论文文件。 |
| `pnpm check` | 准备数据，检查 Astro 模板和 TypeScript。 |
| `pnpm build:fast` | 生成静态页面，跳过 Pagefind。 |
| `pnpm build` | 生成静态页面和双语搜索索引。 |
| `pnpm preview` | 预览最近一次构建的结果。验证全站搜索前先执行完整构建。 |
| `pnpm test` | 测试缺失数据、快照日期，扫描所有页面和站内链接，并在 Chromium 中测试交互。 |
| `pnpm clean` | 清理构建缓存、产物和本地生成的 JSON。 |

## 数据流

- [prepare-data.mjs](scripts/prepare-data.mjs) 读取 `data/papers/*.json`、会议字典、引用快照、数据集、工具和研究团队。逐条比对两份 README 的年度目录，拦截空目录、部分年份、重复 ID、年份错放和标题或链接漂移。修复源数据后在仓库根目录运行 `python3 scripts/render_curated_recent.py`。
- `src/data/papers.generated.json` 和 `public/_data.json` 为本地生成文件，均由 Git 忽略。论文发表年份取目录的 `year`。论文库和趋势页统一标注 OpenAlex 快照日期，只有查询日期不同的记录才在列表中单独注明。详情页的查询日期优先取记录自身的 `retrieved_on`，其余使用 `data/citations.json` 的快照日期。详情页地址沿用论文 ID。
- 研究脉络页直接引用仓库根目录的两份 Markdown。数据集、工具库、研究团队及基准矩阵使用与 README 相同的资源目录。站点每次准备数据时调用 `python3 scripts/yearly_hotspots.py --json-stdout`，直接从目录计算年度标题词频。`updates/hotspots/` 供 README 展示，`updates/wordcloud/` 汇总月度候选。
- 论文库按静态卡片过滤。`q` 是自由文本，`y`、`v`、`t`、`m` 和 `s` 依次表示年份、来源、任务、方法和排序。`a` 精确匹配作者全名，`k` 精确匹配原文关键词短语。年份或来源可多选，方法、作者和原文关键词需同时匹配。例如 `papers/?a=Junbo+Zhang&a=Yu+Zheng` 只返回两人共同署名的论文。
- `s=citations` 按引用量降序排列，已知的零次排在未知值之前。`stage`、`org`、`type` 分别按研究阶段 ID、OpenAlex 机构 ID 和机构类型精确筛选。例子 `papers/?stage=graph&m=STGNN` 仅展示图结构阶段带有 STGNN 标签的论文。
- 机构选择器按收录篇数排序，可搜索机构名、部分中文名与常用简称，或直接输入 OpenAlex 机构 ID。`papers/?org=I139660479&co=I99065089` 仅展示中南大学和清华大学同时署名的论文。`co` 需搭配有效的 `org`，清除主机构时一并移除。
- 全站搜索使用 Pagefind 浏览器 API。详情页分别提供年份与来源，`q`、`year` 和 `venue` 驱动同一组结果和计数。开发模式和快速构建无索引，可使用论文库。搜索页自身不进入索引。

## CI 更新流程

- [Pages](../.github/workflows/pages.yml) 在 PR 和主分支构建中先重新生成双语目录并校验源数据，再计算统计、生成双语页面和搜索索引。主分支通过浏览器测试后部署，发布无需等待图表 PR。
- [目录更新](../.github/workflows/catalog-refresh.yml) 将有变化的 README 和年度图表集中到一个自动更新的 PR，合并后才会改变仓库内的文件。手动修改 README 时仍校验生成区。月度候选单独更新。
- OpenAlex 查询作为独立任务运行，报告保留在 Actions 构件中，引用量与署名机构快照通过单独的 PR 更新。快照合并后触发站点构建，不会再次调用采集任务。站点构建和读者访问均无需请求 OpenAlex。

## 研究阶段和代表作

[阶段规则](../data/lineage.json) 的 `id` 对应两份研究脉络 Markdown 二级标题下的 `<!-- stage: ... -->` 标记。页面读取编号标题和项目符号，双语阶段顺序不一致会中止构建。各阶段按方法标签、研究方向、论文分类或研究主线中的任意一项匹配。`recentYears` 可将匹配范围限定在最新收录年份结束的连续若干年。论文可跨阶段，无匹配的论文仍可按年浏览。

每阶段优先显示奠基论文和代表作，同级优先选择该阶段的第一条研究主线，再参考可用引用量。阶段内的标签链接保留阶段条件。前端未启用 JavaScript 时仍可阅读各阶段说明和代表作。

## 趋势页统计口径

- [引用与机构](src/components/PublicationStats.astro) 按有可用快照的论文统计。每篇论文对同一家机构或同一种类型只计一次。详情页按 OpenAlex 署名记录关联作者与机构，不根据作者姓名或顺序推断当前任职单位。
- [机构研究活动](src/lib/institutions.ts) 以主机构在本库的全部署名论文为统计范围，其他筛选只作用于下方论文列表。年度按论文主年份，作者按该机构署名中的姓名，方法按论文标签，均按篇去重。共同署名包括同一作者署名多个单位的情形。点击年份、方法或共同署名机构可直接核对对应论文。单篇机构直接列出论文。[中文名和常用简称](src/lib/institution-aliases.ts) 同时用于机构选择器和论文库文本检索，统计始终按 OpenAlex ID 分组。
- [方法年度热力图](src/components/MethodTimeline.astro) 按论文主年份分列，默认展示总篇数最高的八个标签，可展开全部。数字可切换篇数和当年占比，颜色始终按占比着色。分母是当年收录论文总数，标签可重叠。单元格通过 `y` 和 `m` 联合筛选。小样本年份应结合篇数解读，最早出现的年份只代表本库记录。
- [组合统计](src/lib/insights.ts) 在构建时读取同一批收录论文。每篇论文内去重，两两组合忽略先后顺序。方法标签可能来自人工标注或规则推断。合著按原始姓名匹配，不做身份消歧，也不推断作者贡献。两张图分别以本组最高篇数为满格。并列按原文名称排序。
- 原文 `Keywords` 栏逐项录入 `keywords`，保留原始短语和大小写，在 `verification.note` 记录来源和页码。未核实可省略。标题词频、月度候选、数据库自动标引和 `Index Terms` 均不计入此字段。
- [趋势页](src/components/PaperInsights.astro) 每年按有非空标注的论文数统计覆盖情况。跨年比较前应检查分母，例如合著统计只能覆盖当年已收录署名的论文。后续可在保留原词的基础上另建同义词映射，并用经过核验的 ORCID 或 OpenAlex 作者 ID 区分同名作者。

## 双语路由与部署

英文站位于部署路径下，中文站增加 `zh/` 前缀。`pathFor` 已处理语言，之后用 `withBase` 加部署前缀。也可将未带语言的路径传给 `localePath`。详情页、搜索页、站点地图和 `robots.txt` 均使用构建环境中的站点地址。

默认发布到 `https://coolgiserz.github.io/Awesome-Traffic-Prediction/`。验证自定义域名根路径时，让构建和测试使用相同的变量。

```sh
(
  export SITE_URL=https://example.invalid SITE_BASE=/
  pnpm build
  pnpm test
)
```

[Pages 工作流](../.github/workflows/pages.yml) 在 PR 上检查两种部署路径，并上传项目子路径预览包。合并到 `main` 后由 GitHub Actions 读取 Pages 设置并部署。可选统计使用仓库变量 `CF_ANALYTICS_TOKEN`，支持纯 token 或 Cloudflare Web Analytics 脚本片段。默认与 PR 预览均关闭统计。

[浏览器回归](scripts/test-site.mjs) 对照所有论文 ID 和两种语言的详情页，检查站内资源、锚点、canonical、语言链接及站点地图。还会实际操作搜索、组合筛选、论文与评测往返、图表提示和手机导航。
