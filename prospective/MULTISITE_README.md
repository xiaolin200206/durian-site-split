# 多站点前瞻测试：Pahang → Penang → Malacca → Johor（→ Perak）

Seremban 的流程原样保留（`prospective_seremban.py` 不动）。新站点用 `prospective_site.py`，
多了一道**出发前预锁定**，预测和模型哈希在拍照之前就定下来，这才叫前瞻。

每个站点四步，站名用小写：`pahang`、`penang`、`malacca`、`johor`（`perak` 备用）。
四个站的预锁定**都已完成**，每站的文件夹里只剩 2–4 步的脚本。
`prepare` 会按预锁定的树规则自动只收单数号树，文件名里没有树号的会被拒收。

| 站 | 预锁定文件 | 预锁定时间 (MYT) | 文件名前缀 | 预标模型 | 状态 |
|---|---|---|---|---|---|
| Pahang | `pahang_prelock.json` | 2026-10-26 13:57 | `p1t1_…` | v0（哈希在预锁定里） | ✅ 2026-10-30 Bentong 采集，11-02 锁定并打分：P1 P2 P4 成立，P3 不成立（0.052 > 0.05） |
| Penang | `penang_prelock.json` | 2026-10-27 14:01 | `pg1t1_…` | v1（`50a84f91…`，锁定时记录） | ✅ 2026-11-06 Balik Pulau 采集（8 棵树，树太高），11-08 锁定并打分：P1 P2 P4 成立，P3 不成立（0.067 > 0.05）；全部树的 post hoc 补充待双号树导出后跑 |
| Malacca | `malacca_prelock.json` | 2026-10-27 14:01 | `ml1t1_…` | 计划 v2，哈希在 `3_lock.sh` 记 | ⚠ Malacca 没去，放弃。这份预锁定原样用于 **Labis（Segamat 县，柔佛）**，2026-11-27 采集；站名改用 `labis`（`labis_prelock.json` 是 Malacca 预锁定的逐字节拷贝），前缀 `lb1t1_…`，脚本在 `labis/`。说明见 `labis/SUBSTITUTION.md`。✅ 11-28 20:50 锁定，20:51–20:56 打分：YOLO11n 0.147，P1 P2 P4 成立，P3 不成立（0.056 > 0.05） |
| Johor | `johor_prelock.json` | 2026-10-27 14:01 | `jh1t1_…` | v2（`0802aeb0…`） | ✅ 2026-11-19 Bukit Gambir（Tangkak）采集，11-20 锁定并打分：P1–P4 全部成立 |
| Klang | `klang_prelock.json` | 2026-11-05 11:41 | `kl1t1_…` | 当天服务器上的版本（v1 或 v2），哈希在 `3_lock.sh` 记 | 待访问（已见州里的新农场；农场在 Jenjarom，Kuala Langat 县） |

四个站的预测 P1–P4、200 个模型哈希、六个类别完全相同（只有站名不同），都沿用 Seremban 的锁定文件。
Penang / Malacca / Johor 的预锁定多了一条**新农场规则**：如果到了发现是语料里已有的农场，这一站从前瞻测试里排除
（图照样可以拿去训练），并在论文里说明。
后面三站的预标模型那时还没训出来，所以预锁定里不记，`lock` 时用 `--pwa-weights` 记下实际用的那个文件——
没有它 `lock` 会拒绝运行。打分的永远是那 200 个冻结的 LOFO 模型，不是预标模型。

## 周五出发前（Pahang）

- [x] 服务器上换好 v0（2026-10-26，`durian_11cls_640_v5_20261018_420b4c52.onnx`，SHA-256 `420b4c52…1dce`）。
- [x] **预锁定已经做好**：`prospective/pahang_prelock.json`（2026-10-26 13:57 MYT）。
      模型哈希沿用 Seremban 锁定文件里的 200 个；预测 P1–P4 和 Seremban 一字不差；树的分配规则 = 单数号树。
- [ ] **今天**把它推到 GitHub，并把它的 SHA-256 发邮件给自己：
      `git add prospective/pahang_prelock.json prospective/pahang prospective/prospective_site.py prospective/MULTISITE_README.md`
      `git commit -m "Pahang prelock (before visit)" && git push`
- [ ] PWA 设置里打开**分享位置**（默认是关的，不开就没有 GPS）。
- [ ] 把 freeze_v0 里的模型拷到 GPU 机器 `/root/autodl-tmp/durian/pwa/durian_11cls_640_v5_20261018_420b4c52.onnx`（lock 时会核对）。
- [ ] v0 从此不动。Pahang 的照片全部上传之前，服务器上不要 `use` 别的模型。

## 现场

- [ ] 20 棵树，**按走的顺序编号 t1, t2, t3…**，张数不限。每棵树第一张拍树干/树牌/手，当分隔符；树间停 30 秒。
- [ ] **单数号树（t1, t3, t5…）= CEA 前瞻测试；双数号树（t2, t4…）= 会议那条线。**这是预锁定里写死的，不能事后换。
- [ ] 文件名 `p1t1_…`（PWA 导出时按树编号，或回来用 `scripts/prepare/rename_with_tree_id.py`）。
- [ ] 小目标、侧叶、背面顺手多拍——这一站的分数本来就定义为下限。
- [ ] 留 1–2 棵没症状的树。
- [ ] 会议那条线唯一的要求：**PWA 的原始预测别被覆盖**（导出时预测和终标分开）。
- [ ] 记：品种、树龄、喷药周期、天气。

## 回来

- [ ] **所有 Pahang 照片都上传完（App 里待上传 = 0）之前，不要 `use` 新模型。**识别是在上传那一刻做的，
      不是拍照那一刻；没传完就换模型，剩下的照片会被 v1 预标。每张照片的 `model` 字段会记下是谁标的。
- [ ] `admin.py export` 导出后，按你记的每棵树起止时间把文件名改成 `p1t1_…`（导出的文件名只有日期和 id，没有树）。
- [ ] QC：在预标基础上改，**逐图找漏**；记账（加/删/改类各多少）。
- [ ] 每个 `leaf_spot_blight`（和 `web_blight`）框手动改成 **Phomopsis 或 Leaf_rot**——产品模型把这两类合在一起了，
      不改的话 `2_prepare.sh` 会停下。
- [ ] `scale_insect` 预标：叶正面的改成 Psyllid，背面的保留（会被去掉）。
- [ ] 随机 40 张关掉预测框从零标一遍（或外包），另存。
- [ ] 正面白色蜡状小虫 → Psyllid；只有背面能认的才 Scale_insect（反正会被去掉）。
- [ ] 导出 YOLO 文件夹：`images/`、`labels/`、`data.yaml`（12 类名字照 PWA 的即可，脚本会映射）。
- [ ] `bash prospective/pahang/2_prepare.sh` → 看 `pahang_prepare_report.txt`。
- [ ] `3_lock.sh` 填数字 → 跑 → **SHA-256 再发一封邮件 / commit**。
- [ ] `4_score.sh`（GPU）。
- [ ] 结果在 `prospective/pahang_result.txt`、`pahang_per_model.csv`。
- [ ] 这一站的图全部进 v1 的训练集；v1 训好、在服务器上 `use` 之后再去 Penang。
      Penang 回来后在 `penang/3_lock.sh` 里填 v1 的文件名（后面两站同理）。

## Pahang 实际执行记录（2026-11-02 补记）

结果、偏差和锁定说明的勘误都在 `README.md`（Bentong 一节）和 `pahang_lock_erratum.md`，这里只记操作上的事。

- 15 棵树，单号 8 棵进测试集；树的起止时间记在手机备忘录里，按"记下的换树时间附近的停顿"切分（另一个仓库的 `audit_pahang.py`）。
- QC 在 PWA 产品的 11 类上做，之后再把 `leaf_spot_blight` 拆成 Phomopsis / Leaf_rot；`web_blight` 判定为另一种病，5 个框删掉。
- 1 张单号树照片没进 QC 项目，模糊，锁定前剔除。
- **锁定时跑错了脚本**：填好的 `3_lock.sh` 被 JupyterLab 传进了 `pahang_640/`，实际运行的是 `pahang/` 里没填的模板，锁定说明里全是占位符，还写了"40 张从零标注"（并没有做）。指纹、模型、预测都没受影响，打分有效；见勘误。

### Pahang 最终记入论文的偏离（2026-11-02 晚核对预锁定后定稿，五条）

1. 没拍分隔照，按记录的起止时间切树。
2. 没做 40 张从零标注。
3. 5 个 web_blight 框判为另一种病，删除而非改类。
4. 合并类 219 框里 21 个改成 algal spot、2 个删除——预锁定只写了改成 Phomopsis 或 Leaf_rot，所以算偏离（数字在勘误里，当时没算）。
5. 1 张未过 QC 的模糊照剔除。

不算偏离的：15 棵树（预锁定写了不足 20 棵同规则）；叶面白色蜡质小虫一律 Psyllid、叶背认出的 scale_insect 删除（这正是预锁定的规则，也是主语料的标注约定，已写进正文 2.2）。

### 后面三站照这个做

- [ ] 现场：**每棵树第一张拍分隔照**（树干或手，一秒钟的事，省掉偏离 1）；先记上一棵的结束时间，再开始下一棵，时间不要重叠。
- [ ] 到了先确认不是语料里已有的农场（新农场规则）；Johor 那站尤其要看，语料里的 Johor 农场在 Muar。
- [ ] QC 时就把 `leaf_spot_blight` 拆成 Phomopsis / Leaf_rot；判成 algal spot 或删除的记个数，写进 `DEVIATIONS`（偏离 4 会再发生，照抄模板句）；`web_blight` 直接删也记个数（偏离 3）；导出前确认这一站的照片全部在 QC 项目里，别再剔除。
- [ ] 40 张从零标注：做就出发前安排外包；不做就在 `3_lock.sh` 里 `N_SCRATCH=0`，并在 `DEVIATIONS` 写明。
- [ ] 上传脚本后先 `head -20 prospective/<站>/3_lock.sh` 看一眼是不是填好的那份再运行。
- [ ] `penang/`、`malacca/`、`johor/` 的 `3_lock.sh` 已经加了检查：照片数、访问日期、县/区、预标模型文件、`N_SCRATCH` 任何一项没填就停；锁定前会把整段说明打印出来，要输入 yes 才锁。
- [ ] `4_score.sh` 最后的 `shutdown` 视情况删掉（打完分还要备份就删）。
- [ ] 打完分：在 `prospective/site_facts.json` 里照 pahang 那段加这一站的事实（日期、张数、QC 计数、偏离），然后
      `python scripts/applied/prospective_sites_summary.py` → `python scripts/applied/paper_analysis.py`（图 2a 自动加一颗星）
      → `python paper/render.py` → `python paper/render_supp.py`（补充材料自动多两张表）→ `python verify_applied.py`。
      verify 会因为正文里 "Tables S9–S12"、"Table S13"、"two farms"、"seven of eight" 这些手写的计数而报错——这是提醒你改正文，
      不是 bug；改完 `paper/manuscript_template.md` 再跑一次。Note S6（新站的预锁定、偏离）要手写进 `render_supp.py`。

## Penang / Malacca / Johor

和 Pahang 一样，区别只有三处：
- 文件名前缀分别是 `pg1` / `ml1` / `jh1`（`pg1t1_…`、`pg1t2_…`）。
- `3_lock.sh` 顶上多填三样：这一站实际预标用的模型文件（`PWA_FILE`、`PWA_VERSION`）、访问日期、农场所在的县/区。
  导出的 `photos.csv` 里 `model` 一栏应该全是这个版本。
- 到了先确认不是语料里已有的农场（新农场规则）。

## 类别映射（脚本里已写好）

PWA 产品模型是 11 类：algal_spot, leaf_spot_blight, leafhopper_damage, pink_disease, psyllid,
psyllid_damage, root_disease, scale_insect, stem_borer, web_blight, weevil_damage。

| PWA 名 | 论文索引 |
|---|---|
| algal_spot | 0 Algal |
| leaf_spot_blight, web_blight | **人工改成 1 Leaf_rot 或 2 Phomopsis**（脚本拒收没改的） |
| psyllid | 3 Psyllid |
| psyllid_damage | 4 Psyllid_damage |
| leafhopper_damage | 5 leaf_hopper_damage |
| scale_insect（叶背）、root_disease、pink_disease、stem_borer、weevil_damage | 框去掉，图保留 |

遇到别的写法脚本会报错停下，在 `ALIASES` 里补一行再跑。

## 文件

| 文件 | 内容 |
|---|---|
| `prospective_site.py` | `prelock` → `prepare` → `lock` → `score` |
| `<site>_prelock.json` | 200 个 LOFO 权重哈希、v0 哈希、P1–P4、采集协议（出发前） |
| `<site>_640/` | 测试集（prepare 生成） |
| `<site>_lock.json` | 预锁定哈希 + 测试集指纹 + QC 记账（打分前） |
| `<site>_per_model.csv`、`<site>_result.txt` | 结果 |

`.gitignore` 里照 Seremban 每站加四行，让新站的图进仓库（`pahang` 换成各站站名）：

```
!prospective/pahang_640/images/
!prospective/pahang_640/images/**
!prospective/pahang_640/labels/
!prospective/pahang_640/labels/**
```

## 测试

`prospective_site.py` 的 prelock / prepare / lock 在假数据上跑通过；篡改标签后 score 会拒绝；
重复 prelock、没有 prelock 就 prepare、站名不合法都会被拦下。score 的评估部分和 Seremban 版逐字相同。
`lock --pwa-weights` 也在假数据上测过：预锁定里没有预标模型时不带 `--pwa-weights` 会拒绝、文件不存在会拒绝、
不会留下半个锁定文件；Pahang 那种预锁定里已有预标模型的，不带也照常锁定。
