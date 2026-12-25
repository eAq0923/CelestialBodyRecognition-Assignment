from __future__ import annotations
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from .io import read_json
from .external import REFERENCES
from .data import CLASSES
from .analysis import MODEL_LABELS

NAMES = {"logistic": "逻辑回归", "hist_gradient_boosting": "梯度提升树", "mlp": "MLP（完整特征）",
    "mlp_photometry": "MLP（仅测光/形态）", "mlp_no_engineering": "MLP（无派生特征）"}
NAVY, TEAL, MUTED = colors.HexColor("#172d48"), colors.HexColor("#087f83"), colors.HexColor("#617187")


def build_report(results="results", pdf_path="output/pdf/sdss_dr18_report.pdf", markdown_path="reports/report.md"):
    out = Path(results)
    quality, manifest, details = [read_json(out/name) for name in ["data_quality.json", "run_manifest.json", "details.json"]]
    summary = pd.read_csv(out/"summary.csv")
    metrics = pd.read_csv(out/"metrics.csv")
    config = manifest["config"]
    expected = {(name, seed) for name in config["models"] for seed in config["seeds"]}
    actual = set(zip(metrics.model, metrics.seed))
    if "finished_at_utc" not in manifest or actual != expected or len(metrics) != len(expected):
        raise ValueError("A complete, consistent training run is required before reporting")
    if not {"mlp", "mlp_photometry", "mlp_no_engineering"}.issubset(summary.model):
        raise ValueError("The assignment report requires the main MLP and both ablations")
    by_name = summary.set_index("model")
    main, photo, raw = [by_name.loc[n] for n in ["mlp", "mlp_photometry", "mlp_no_engineering"]]
    best = summary.loc[summary.accuracy_mean.idxmax()]
    main_runs = [d for d in details if d["model"] == "mlp"]
    pooled = np.sum([d["confusion_matrix"] for d in main_runs], axis=0)
    total = pooled.sum()
    diag = np.diag(pooled)
    precision = diag / pooled.sum(axis=0)
    recall = diag / pooled.sum(axis=1)
    f1 = 2 * precision * recall / (precision + recall)
    redshift_delta = (main.accuracy_mean-photo.accuracy_mean)*100
    engineering_delta = (main.accuracy_mean-raw.accuracy_mean)*100
    report_date = manifest["finished_at_utc"][:10]
    Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
    Path(markdown_path).parent.mkdir(parents=True, exist_ok=True)
    font_path = Path(__file__).resolve().parents[2] / "assets/fonts/SDSSReportSans.ttf"
    pdfmetrics.registerFont(TTFont("ReportSans", str(font_path)))
    styles = {
        "title": ParagraphStyle("TitleCN", fontName="ReportSans", fontSize=28, leading=39, textColor=NAVY, spaceAfter=20),
        "subtitle": ParagraphStyle("SubtitleCN", fontName="ReportSans", fontSize=14, leading=23, textColor=MUTED, spaceAfter=16),
        "h1": ParagraphStyle("HeadingCN", fontName="ReportSans", fontSize=19, leading=27, textColor=NAVY, spaceAfter=14),
        "h2": ParagraphStyle("SectionCN", fontName="ReportSans", fontSize=12, leading=19, textColor=TEAL, spaceBefore=11, spaceAfter=7),
        "body": ParagraphStyle("BodyCN", fontName="ReportSans", fontSize=10.2, leading=17.3, textColor=NAVY, wordWrap="CJK", spaceAfter=8),
        "small": ParagraphStyle("SmallCN", fontName="ReportSans", fontSize=8.3, leading=13, textColor=MUTED, wordWrap="CJK", spaceAfter=6),
        "cell": ParagraphStyle("CellCN", fontName="ReportSans", fontSize=8.3, leading=12.5, textColor=NAVY, wordWrap="CJK"),
        "stat": ParagraphStyle("StatCN", fontName="ReportSans", fontSize=22, leading=30, textColor=TEAL, alignment=TA_CENTER),
    }
    story, md = [], []
    width = A4[0] - 94

    def paragraph(text, kind="body"):
        story.append(Paragraph(escape(str(text)), styles[kind]))
        md.append(str(text) + "\n")

    def heading(text, level=1):
        story.append(Paragraph(escape(text), styles["h1" if level == 1 else "h2"]))
        md.append("#" * (level+1) + " " + text + "\n")

    def page(title):
        if story:
            story.append(PageBreak())
        heading(title)

    def table(headers, rows, widths=None):
        data = [[Paragraph(escape(str(v)), styles["cell"]) for v in row] for row in [headers]+rows]
        t = Table(data, colWidths=widths or [width/len(headers)]*len(headers), repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dcebed")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f3f6f9")]),
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 7),
            ("RIGHTPADDING", (0,0), (-1,-1), 7), ("TOPPADDING", (0,0), (-1,-1), 7),
            ("BOTTOMPADDING", (0,0), (-1,-1), 7), ("LINEBELOW", (0,0), (-1,0), 0.8, TEAL),
        ]))
        story.extend([t, Spacer(1, 10)])
        md.append("| " + " | ".join(map(str,headers)) + " |")
        md.append("| " + " | ".join(["---"]*len(headers)) + " |")
        md.extend("| " + " | ".join(map(str,row)) + " |" for row in rows)
        md.append("")

    def figure(name, caption, max_height=270):
        path = out/"figures"/name
        if not path.exists():
            paragraph("图像未生成："+name, "small")
            return
        from PIL import Image as PILImage
        with PILImage.open(path) as image:
            w, h = image.size
        factor = min(width/w, max_height/h)
        story.append(Image(str(path), width=w*factor, height=h*factor, hAlign="CENTER"))
        paragraph(caption, "small")
        md.append(f"![{caption}](../{path.as_posix()})\n")

    paragraph("PYTHON 大数据分析 · 课程大作业", "subtitle")
    paragraph("SDSS DR18\n天体类型识别".replace("\n", " / "), "title")
    paragraph("基于测光、形态与红移的可复现分类实验", "subtitle")
    story.append(Spacer(1, 16))
    table(["原始观测", "类别", "重复评估"], [["100,000 条", "星系 / 类星体 / 恒星", "3 次分层随机划分"]])
    paragraph(f"主 PyTorch 模型平均准确率：{main.accuracy_mean:.2%}", "stat")
    paragraph(f"三次样本标准差：{main.accuracy_std*100:.3f} 个百分点；平均 Macro-F1：{main.macro_f1_mean:.4f}。", "body")
    paragraph(f"结果来自完整真实数据的 {manifest['total_model_runs']} 次实际训练，非示例或模拟指标。", "body")
    story.append(Spacer(1, 15))
    paragraph(f"实验日期：{report_date}    运行设备：CPU    框架：PyTorch {manifest['packages']['torch']}", "small")
    paragraph("任务依据：1.jpg → 2.jpg → 3.jpg；提交截止日期：2026-12-31。作者身份信息未提供，本报告未编造姓名、学号或组员。", "small")
    paragraph("数据来自作业指定 Kaggle 数据集，外部天体图像来自 SDSS SkyServer。外部图像用于定性展示，未用于本次模型训练。", "small")

    page("01 任务、数据与质量审计")
    paragraph("本任务依据亮度、五波段测光、光通量、形态及红移等观测，预测 GALAXY（星系）、QSO（类星体）与 STAR（恒星）。第三张任务图中的“学生学业状态”与前两张冲突，本报告将其视为模板遗留，保留三次划分评估和 PyTorch/PDF 交付要求。")
    paragraph("原始数据为 SDSS_DR18.csv，共 43 列：42 个属性与 1 个类别标签。原始类别数量与任务图片完全一致。数据下载链接与 SHA-256 校验值记录在 data/provenance.json。[1]")
    table(["标签", "含义", "原始数量", "占比"], [[c, {"GALAXY":"星系", "QSO":"类星体", "STAR":"恒星"}[c], f"{quality['class_counts'][c]:,}", f"{quality['class_counts'][c]/quality['raw_rows']:.3%}"] for c in CLASSES])
    paragraph(f"普通空值共 {quality['literal_null_cells']} 个，但 {quality['affected_rows']} 行含有 {quality['sentinel_minus9999_cells']} 个 -9999 缺测标记；直接使用 isna() 会漏掉这些问题。以固定物理规则把这些无效测量置为缺失，不删除整行；负光通量共 {quality['negative_flux_cells_preserved']} 个、小幅负红移共 {quality['negative_redshifts_preserved']:,} 个均保留。负测量可能来自噪声或径向运动，不等同于缺测。[2,3]")
    paragraph(f"精确整行重复为 {quality['exact_duplicate_rows']}。按 RA/Dec 四舍五入至小数点后 7 位识别对象，发现一组相同坐标的 GALAXY 重复光谱观测，保留文件中的第一条后剩余 {quality['unique_rows']:,} 条。未发现同坐标的冲突标签。这样可避免同一天体进入训练与验证两侧。")
    figure("data_overview.png", "图 1  原始类别分布与无效观测单元格统计。", 235)

    page("02 观测属性与类别关系")
    paragraph("色指数表示两个波段星等之差，可反映光谱形状。颜色图中三类天体占据的区域有差别，但存在明显重叠，因此简单线性边界难以完全区分。图中固定随机抽取 12,000 个对象用于显示，模型训练仍使用完整划分。")
    figure("color_color.png", "图 2  u-g 与 g-r 的颜色分布；坐标轴限定显示范围，未据此删除训练数据。", 270)
    paragraph("红移对恒星与远距离天体有显著区分力。下面的原始红移分布只把显示范围收拢到 [-0.02, 2.0]，没有删除训练数据；各类曲线归一化为密度，便于比较分布。")
    figure("redshift_by_class.png", "图 3  原始红移的类别条件分布；显示范围仅用于可读性。", 225)
    paragraph("给定的 PSF 星等与同波段星等之差可以作为经验性的轮廓差异指标，形态信息也有助于分类。由于 CSV 没有明确说明普通 u/g/r/i/z 列是否为 cModelMag，本报告不把它命名为官方 psfMag-cModelMag 指标。")
    figure("profile_difference.png", "图 4  g 波段 PSF 星等与给定 g 星等的经验差值分布。", 225)
    paragraph("红移、r 波段半径和经验差值的稳定变换后分布如下。绘图按全数据分位数收拢尾部，仅用于展示；训练截断阈值另在训练子集内拟合。")
    figure("feature_distributions.png", "图 5  稳定变换后的红移、r 波段半径与经验差值分布。", 195)

    page("03 预处理与特征工程")
    table(["步骤", "处理方式与依据"], [
        ["排除无关字段", "删除 objid、specobjid、run、rerun、camcol、field、plate、mjd、fiberid；RA/Dec 仅用于去重与图像查询。"],
        ["固定有效性规则", "-9999、非有限数置缺失；半径须 >0，轴比须在 (0,1]；星等仅排除范围 (-40,60) 之外的明显无效值。"],
        ["缺失与异常尾部", "仅在训练子集计算中位数填补，以及 0.1% / 99.9% 分位截断；保留对象，不按类别删异常点。"],
        ["固定数值变换", "光通量 asinh(flux/10) 保留符号；半径 log(1+radius)；红移 asinh(100*redshift) 强调近零区域。"],
        ["量纲统一", "训练集中心中位数与 IQR 缩放；零 IQR 设为 1。验证数据仅 transform，不参与拟合。"],
        ["类别不平衡", "逻辑回归与梯度提升树使用 balanced；MLP 使用训练标签的逆频率交叉熵权重。"],
    ], [84, width-84])
    paragraph("30 个原始测光/形态字段加 redshift 共 31 维；另外构造 18 维：4 个相邻波段色指数、4 个 PSF 色指数、5 个 PSF 星等减给定星等、5 个 petroRad/petroR50 半径比，最终 49 维。仅测光实验为 48 维。")
    paragraph("普通 u/g/r/i/z 列没有附带完整原始 SQL 与测量口径说明，因此不擅自认定为 modelMag 或 cModelMag。这里的 PSF 差是经验特征，不等同于 SDSS 官方 psfMag-cModelMag 分类量；半径比也不是 R90/R50 浓集度。[2]")
    figure("correlation.png", "图 4  部分观测与派生特征的 Spearman 相关性；强相关说明存在冗余。", 280)

    page("04 模型与严格的评估流程")
    paragraph(f"外层采用分层随机 9:1 划分，种子为 {', '.join(map(str, config['seeds']))}。去重后每轮训练 {metrics.train_rows.iloc[0]:,} 条、验证 {metrics.validation_rows.iloc[0]:,} 条。不同模型共用同一轮成员，划分清单保留原始 source_row 与 object_key，便于审计。")
    paragraph("外层验证只用于最终评估。MLP 先在外层训练数据内部再划分 9:1，使用内层 Macro-F1 选择轮数；填补/缩放也只在内层拟合数据上学习。随后重新初始化模型和预处理器，在全部外层训练集按选定轮数及已确定学习率序列从头训练，最后一次性预测外层验证集。外层标签不参与早停、调参或预处理拟合。[7]")
    table(["模型", "预先固定的主要设置"], [
        ["逻辑回归", "C=1；balanced；max_iter=2000。"],
        ["直方图梯度提升树", "最多 220 轮；学习率 0.08；31 叶；最小叶 30；L2=1；训练数据内部早停。"],
        ["PyTorch MLP", f"输入 → 128 → 64 → 3；每个隐层 Linear/BatchNorm/ReLU/Dropout({config['dropout']})。"],
        ["MLP 优化", f"AdamW，初始学习率 {config['learning_rate']}，weight_decay={config['weight_decay']}；batch={config['batch_size']}；最多 {config['epochs']} 轮。"],
        ["MLP 停止与稳定性", f"内层 Macro-F1 连续 {config['patience']} 轮未改善则停止；停滞 4 轮学习率减半；梯度范数截断 5；固定随机种子与 CPU 确定性运算。"],
    ], [91, width-91])
    paragraph("加权损失：w_c = N_train / (3*n_c)。实现使用 PyTorch CrossEntropyLoss(weight=w)，其 mean 归约按批内样本权重总和归一化，避免将其误写成无权平均。[6]")
    paragraph("主要指标为三次准确率的算术平均，同时报告样本标准差（ddof=1）、Macro-F1、平衡准确率、逐类别精确率/召回率和混淆矩阵。所有超参数在本轮实验前由 config.json 固定；未按外层结果反复调优。")
    paragraph("三次随机留出并非三折交叉验证；验证样本之间可能重叠。标准差反映划分波动，不能解释为独立测试集置信区间。项目尚无独立外部测试集，无法据此宣称对其他巡天或新总体达到相同精度。")

    page("05 三次完整实验的实测结果")
    summary_rows = [[NAMES[row.model], f"{row.accuracy_mean:.3%}", f"{row.accuracy_std*100:.3f}", f"{row.macro_f1_mean:.4f}", f"{row.balanced_accuracy_mean:.4f}"] for row in summary.itertuples()]
    table(["模型", "平均准确率", "标准差(pp)", "Macro-F1", "平衡准确率"], summary_rows, [138, 83, 85, 72, width-378])
    paragraph(f"主 PyTorch MLP 的平均准确率为 {main.accuracy_mean:.3%}，Macro-F1 为 {main.macro_f1_mean:.4f}。本轮最高平均准确率为 {NAMES[best.model]} 的 {best.accuracy_mean:.3%}；这属于同一评估协议下的观察性比较，没有额外独立测试集确认排名。")
    table(["实验种子", "MLP 准确率", "Macro-F1", "内层选定轮数", "训练+评估秒"], [[str(d["seed"]), f"{d['accuracy']:.3%}", f"{d['macro_f1']:.4f}", str(d["training"]["best_epoch"]), f"{d['seconds']:.1f}"] for d in main_runs], [83, 100, 93, 112, width-388])
    figure("model_comparison.png", "图 5  三次均值与样本标准差。横轴从 75% 起，误差棒不表示置信区间。", 245)
    paragraph(f"15 次模型训练和评估的累计实测时间为 {metrics.seconds.sum():.1f} 秒，另有下载、探索与报告生成开销。计时包含内层训练及全训练集重训，不等同于单次前向推理速度。", "small")

    page("06 逐类别表现与错误分析")
    figure("confusion_mlp.png", "图 6  主 MLP 三次验证预测的混淆矩阵，合计 30,000 次预测事件；不同轮次可能包含同一对象。", 260)
    table(["类别", "预测事件数", "Precision", "Recall", "F1"], [[c, str(pooled[i].sum()), f"{precision[i]:.4f}", f"{recall[i]:.4f}", f"{f1[i]:.4f}"] for i,c in enumerate(CLASSES)])
    errors = [(int(pooled[i,j]),CLASSES[i],CLASSES[j]) for i in range(3) for j in range(3) if i!=j]
    errors.sort(reverse=True)
    paragraph(f"合并后共有 {int(total-diag.sum())} 次错误预测。数量最多的方向为 {errors[0][1]} → {errors[0][2]}（{errors[0][0]} 次），其次为 {errors[1][1]} → {errors[1][2]}（{errors[1][0]} 次）。这些是预测事件数，不是去重后的错误对象数。")
    paragraph("QSO 为少数类，应结合召回率与 Macro-F1 判断效果，避免多数类主导的准确率掩盖误差。颜色或形态重叠、低信噪比、异常观测及光谱选择偏差都是可能原因；本实验没有逐一复核错误天体的原始光谱，不能把这些解释当作已证实的因果结论。")
    paragraph("results/predictions/ 为每轮、每个模型保留 source_row、坐标、真实标签、预测标签和三个概率，可用于定位误判。概率受类别加权损失影响，未经独立校准，不宜直接解释为部署场景的真实类别后验。")

    page("07 消融实验与训练行为")
    paragraph(f"去掉红移后，MLP 平均准确率为 {photo.accuracy_mean:.3%}；加入红移带来的变化为 {redshift_delta:+.3f} 个百分点。红移与天体类型具有较强联系，但其获取需要光谱等额外观测。含红移的成绩只适用于具备此观测的样本，纯成像应用应参考无红移结果。")
    paragraph(f"不加入 18 个派生特征的 MLP 平均准确率为 {raw.accuracy_mean:.3%}；加入派生特征的变化为 {engineering_delta:+.3f} 个百分点。派生特征并不保证提升，重复测量编码的信息可能已由网络学习，也可能引入冗余；仅凭三次随机划分不做显著性断言。")
    figure("training_curves.png", "图 7  主模型内层训练损失与内层停止集 Macro-F1；虚线为选定的重训轮数，非外层验证调参。", 240)
    table(["种子", "内层拟合", "内层停止", "全外层重训", "特征维度"], [[str(d["seed"]), f"{d['training']['inner_fit_rows']:,}", f"{d['training']['inner_stop_rows']:,}", f"{d['training']['refit_rows']:,}", str(d["features"])] for d in main_runs])
    paragraph("训练损失使用加权交叉熵，停止指标为不加权 Macro-F1，两者走势不必严格一致。不同种子的最佳轮数也可能不同。网络重训阶段按内层确定的轮数运行，不再查看外层验证集以挑选某一轮。")

    page("08 真实外部图像与扩展边界")
    external_path = out/"external_sources.json"
    external = read_json(external_path) if external_path.exists() else {"records":[]}
    good = sum(r["status"]=="ok" for r in external["records"])
    paragraph(f"通过 RA/Dec 调用 SDSS DR18 SkyServer 图像服务，固定种子每类抽取 3 个 r 星等在 [14,18.5] 的对象，成功取得 {good}/9 张 256×256 JPEG，像素尺度 0.4 角秒。[4] 每张图记录坐标、原始 source_row、完整 URL、请求时间和 SHA-256。")
    figure("sdss_cutouts.png", "图 8  真实 SDSS 图像。图上的类别来自本地 CSV，并非从外部服务获取后输入模型。", 445)
    paragraph("此部分完成外部数据获取及定性展示，没有训练 CNN 或多模态模型，也不声称图像提高了上述准确率。后续可在固定对象级划分内扩展到图像编码器或 Gaia/WISE/2MASS 交叉匹配，必须记录匹配半径、缺失机制及一对多冲突，并禁止输入外部类别标签。", "small")

    page("09 复现、局限与结论")
    heading("复现与交付", 2)
    paragraph("README.md 给出从新建虚拟环境到一键运行的完整 PowerShell 命令。配置固定在 config.json，依赖记录于 requirements.txt 与 requirements-lock.txt；python -m sdss_classifier run 可重建数据探索、模型、验证预测和报告。独立预测命令可读取无 class 列的 CSV。")
    paragraph("原始 CSV、环境、逐条预测和模型不加入 Git；本地文件已生成，其他环境可通过脚本重新获取和训练。小型结果表、图表、报告和代码可一并审阅。source_row 采用从 0 开始的数据行编号，不含 CSV 表头。")
    paragraph("数据 SHA-256："+manifest["data_sha256"], "small")
    paragraph(f"Python：{manifest['python'].split()[0]}；NumPy：{manifest['packages']['numpy']}；pandas：{manifest['packages']['pandas']}；scikit-learn：{manifest['packages']['scikit-learn']}；PyTorch：{manifest['packages']['torch']}。", "small")
    heading("局限", 2)
    paragraph("本 CSV 为经过光谱选源的观测子集，不是对全部天空天体的无偏抽样。完整 SQL、选择函数、测量误差及消光字段缺失，无法消除由样本选择、测光误差和前景消光造成的偏差。源文件 objid/specobjid 已被写为低精度科学记数法，不能恢复精确原始 ID；外部查询因此使用坐标。")
    paragraph("物理规则与尾部截断提高数值稳定性，也可能削弱稀有真实天体的极端信号；类别权重改变了优化目标与概率校准。当前协议为同源随机划分，未验证按观测批次、天空区域、时间或其他巡天划分时的泛化。所有模型共用同样外层划分，但不同优化算法的内层训练行为有差异。")
    heading("结论", 2)
    paragraph(f"本项目在真实 SDSS DR18 数据上完成了缺测语义处理、对象去重、特征工程和三次重复评估。主 PyTorch MLP 平均准确率为 {main.accuracy_mean:.3%}，平均 Macro-F1 为 {main.macro_f1_mean:.4f}；最好的观测均值来自 {NAMES[best.model]}。消融实验量化了红移与派生特征的作用，并保留了未带来提升的结果。当前结果支持同源数据上的方法比较，下一步应以独立巡天/区域测试和概率校准检验实际应用能力。")

    page("附录 A  字段字典与输入策略")
    table(["字段/组", "数量", "含义与单位", "本项目用途"], [
        ["objid / specobjid", "2", "测光/光谱对象编号；CSV 中精度已损失", "不进入模型"],
        ["ra / dec", "2", "赤经/赤纬，度", "去重、外部图像查询"],
        ["u / g / r / i / z", "5", "五波段给定星等，mag；测量口径不作额外推断", "原始输入、色指数"],
        ["run / rerun / camcol / field", "4", "测光处理批次、相机列与视场编号", "排除批次/编号偏差"],
        ["plate / mjd / fiberid", "3", "光谱板号、修正儒略日、光纤号", "不进入模型"],
        ["petroRad_[ugriz]", "5", "Petrosian 半径，arcsec", "log1p、半径比"],
        ["petroFlux_[ugriz]", "5", "Petrosian 光通量；按 SDSS 同名字段通常为 nanomaggies", "保留负值，asinh"],
        ["petroR50_[ugriz]", "5", "含 Petrosian 光通量 50% 的半径，arcsec", "log1p、半径比"],
        ["psfMag_[ugriz]", "5", "PSF 拟合星等，mag", "色指数、与给定星等之差"],
        ["expAB_[ugriz]", "5", "指数轮廓模型轴比 b/a，无量纲", "有效范围 (0,1]"],
        ["redshift", "1", "红移，无量纲；允许小幅负值", "主模型输入；消融时排除"],
        ["class", "1", "GALAXY / QSO / STAR", "仅监督标签，永不作为特征"],
    ], [133, 36, 197, width-366])
    paragraph("表内字段总数为 43；原始属性为 42。上述物理含义参考 SDSS 同名字段定义，[2,3] 中的观测定义适用于理解字段，不代表已验证 Kaggle 提取过程的所有细节。")
    heading("派生字段", 2)
    paragraph("color_a_b = mag_a - mag_b（4）；psf_color_a_b = psfMag_a - psfMag_b（4）；psf_minus_mag_b = psfMag_b - mag_b（5）；radius_ratio_b = petroRad_b / petroR50_b（5）。所有派生量在处理原始缺测之后计算，缺测继续传播，再由训练集统计量填补。")

    page("附录 B  参考资料与审计索引")
    for i, ref in enumerate(REFERENCES, 1):
        paragraph(f"[{i}] {ref['title']}", "body")
        paragraph(ref["url"], "small")
    paragraph("数据与图像归原数据提供方；图像来源：Sloan Digital Sky Survey / SkyServer。发布或进一步使用时应按 SDSS 数据使用与致谢说明执行。[5]", "small")
    heading("可核查结果文件", 2)
    table(["文件", "内容"], [
        ["results/metrics.csv + summary.csv", "逐轮指标、三次均值及样本标准差"],
        ["results/details.json", "逐类报告、混淆矩阵、内层训练历史"],
        ["results/run_manifest.json", "运行配置、环境、数据哈希、时间与 Git 状态"],
        ["results/splits/ + predictions/", "全部划分成员及逐条验证预测（本地）"],
        ["results/external_sources.json", "逐图坐标、来源、时间与校验和"],
        ["tests/test_integrity.py", "物理缺测语义、标签隔离、泄漏防护与重复对象检查"],
    ], [220, width-220])

    def decorate(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(2)
        canvas.line(47, h-34, w-47, h-34)
        canvas.setFont("ReportSans", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(47, h-27, "SDSS DR18 | 天体类型识别 · 课程实验报告")
        canvas.drawString(47, 26, "真实数据 / 三次重复评估 / PyTorch")
        canvas.drawRightString(w-47, 26, f"{doc.page}")
        canvas.restoreState()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=47, leftMargin=47,
        topMargin=54, bottomMargin=47, title="SDSS DR18 天体类型识别实验报告", author="Course project",
        subject="Reproducible PyTorch celestial classification with three repeated holdout splits")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    Path(markdown_path).write_text("# SDSS DR18 天体类型识别实验报告\n\n"+"\n".join(md), encoding="utf-8")
    return Path(pdf_path)
