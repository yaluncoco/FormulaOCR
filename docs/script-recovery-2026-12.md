# FormulaOCR 1.2.1：上下标识别验证

2026-12-12，Windows x64，CPU，Python 3.10.22，PaddlePaddle 3.2.0。基线为 v1.2.0 源码 `eb505b8`，两版使用相同的本地 `PP-FormulaNet_plus-S` 权重和依赖。原图从用户提供的截图中无缩放裁出，仅保留 512 × 71 的公式区域。

## 问题和处理

旧版的模型在解码时已经返回 `\mathrm { S o f t m a x _ _ c{ c  l } }`。MathML 只是呈现了错误的嵌套，并不是错误源头。单纯等比缩放后，预处理又将整行缩放回相同的输入尺寸。新版对重复的 `_`、`^` 和伴随脚标的特定括号缺失，改用两种纵向采样重新识别整行。

- 复用当前 Paddle 预测器，同一张图片只读盘一次。正常公式不额外推理；脚标检查最多增加两次推理，不更换模型、不联网。遇到明显冲突会提前结束。
- 两次复读必须得到相同修复方案。原式的运算符、变量、其他脚标及可辨识的标签字符必须匹配；只替换损坏位置，不按 `Softmax`、`col` 等词典猜测。控制空格、悬空括号尺寸命令等还必须与复读的括号位置和乘积对应。
- 超大图、复杂环境、无法确定的脚标、预测冲突或重试异常均保留初次结果；仍有重复脚标等异常时界面提示核对。正常手动编辑不触发 OCR 纠错。
- 将简单的正体名称和脚标分组，保证 MathML/Word 中整个名称与下标对应。处理明显的深底浅字输入；加载模型配置优先使用 PyYAML 的 `CSafeLoader`，缺少原生扩展时使用 `SafeLoader`。

修复后原图的实际输出：

```tex
\delta_{\mathrm{lat}} = \mathrm{Softmax}_{\mathrm{col}} \big ( S_{\mathrm{BCA}}^{\top} \big ) \cdot V
```

## 本机前后对照

| 样本与检查项 | v1.2.0 | v1.2.1 |
| --- | ---: | ---: |
| 原图及变体：MathML 的同一个 `msub` 下包含完整 `Softmax` 和 `col` | 0/23 | 23/23 |
| 原图及变体：整式可见符号序列匹配 | 0/23 | 22/23 |
| 只重绘原图下标（20 种标签）：整式可见符号序列匹配 | 9/20 | 18/20 |
| 另用 Times New Roman 绘制的 16 条表达式：整式可见符号序列匹配 | 10/16 | 12/16 |

第一组包括原图、0.5–3 倍九档等比缩放、两种留白、紧裁、自动对比度、低对比度、模糊、锐化、JPEG 质量 55/75/90、两种深色背景和一次双线性缩小。强压缩 JPEG（质量 55）仍可能在 `δ` 上多出波浪号。换标签的样例中，`j` 仍有重复且会提示核对，`sum` 被读成 `sun`；合法但读错的单词不做强制改写。另绘样例中还有名称、等号或参数误读。

整式符号检查是对 MathML 文本节点依序拼接后与期望字符比较，不等同于 LaTeX 逐字一致或公式语义正确。另有结构测试分别检查 MathML、Word MathML 及 OMML 的 `(δ, lat)`、`(Softmax, col)`、`(S, BCA, ⊤)`。以上为定向回归集，包含同一原图的多次变换，不代表通用准确率。

同机独立进程测得模型初始化约 5.23 → 1.01 秒（各一次）。14 个不触发复读的另绘样例，热推理中位数两版均约 0.44 秒。第一组 23 个样例，推理中位数从 0.45 增至 1.45 秒，主要成本是两次交叉检查。这些时间不含浏览器预览。

## 回归与复现

在仓库根目录运行，模型应预先缓存在 `model/PP-FormulaNet_plus-S` 下，或通过 `FORMULA_OCR_DATA_DIR` 指向已有 `model` 的数据根目录。单元测试没有权重时跳过模型检查，不会自动下载。

```powershell
python -m unittest formula_ocr_app.recognition_tests.ScriptRecoveryTests
python -m formula_ocr_app.app --self-test --self-test-model PP-FormulaNet_plus-S --self-test-image formula_ocr_app/testdata/softmax_col.png
python -m unittest formula_ocr_app.recognition_tests formula_ocr_app.update_tests formula_ocr_app.runtime_tests formula_ocr_app.ui_tests
python -m formula_ocr_app.app --word-mathml-self-test
```

四个测试模块共 181 项，178 项通过，3 项跳过（2 项 Windows 符号链接权限、1 项缺少可选的 UniMERNet ONNX 权重）。53 项 Word/MathML 用例通过。目录版 EXE 已验证运行库、UI、Word/MathML、浏览器预览、原图和百分比区间；另用桌面窗口真实跑通载图、后台识别、编辑区、预览与复制。
