#!/usr/bin/env python3
"""Build advisor report PPT from PPT大纲_本轮汇报.md content."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import nsmap
from pptx.oxml import parse_xml
from pptx.util import Emu, Inches, Pt

OUT = Path("/root/LG_Med/experiments/archive/docs/进度汇报_文本引导分割_本轮.pptx")
ASSETS = Path("/root/LG_Med/experiments/archive/docs/ppt_assets")
FAIL_IMG = Path("/root/LG_Med/outputs/samples/sgseg_viz/failures/fail1_dice0.000_wrong_place.png")
MID_IMG = Path("/root/LG_Med/outputs/samples/sgseg_viz/mid_dice0.874_sub-s09320_ses-e22690_run-1_bp-chest_vp-ap_cr.png")

# palette: academic, restrained
NAVY = RGBColor(0x1B, 0x2A, 0x4A)
ACCENT = RGBColor(0xC4, 0x5C, 0x26)  # terracotta for emphasis, not purple
DARK = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT_BG = RGBColor(0xF7, 0xF5, 0xF2)
LINE = RGBColor(0xD0, 0xCB, 0xC4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xEE, 0xEB, 0xE6)
WARN_BG = RGBColor(0xF8, 0xEB, 0xE3)


def set_run(run, text, size=18, bold=False, color=DARK, font="Microsoft YaHei"):
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    # also set east asian font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    if ea is None:
        from pptx.oxml.ns import qn
        ea = parse_xml(
            f'<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{font}"/>'
        )
        rPr.append(ea)


def add_text_box(slide, left, top, width, height, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    set_run(run, text, size=size, bold=bold, color=color)
    return box


def add_para(tf, text, size=16, bold=False, color=DARK, space_before=6, space_after=4, level=0):
    if tf.paragraphs[0].text == "" and len(tf.paragraphs) == 1 and not tf.paragraphs[0].runs:
        p = tf.paragraphs[0]
    else:
        p = tf.add_paragraph()
    p.level = level
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    run = p.add_run()
    set_run(run, text, size=size, bold=bold, color=color)
    return p


def add_bullets(slide, left, top, width, height, items, size=16):
    """items: list of str or (str, bold)"""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        if isinstance(it, tuple):
            text, bold = it
        else:
            text, bold = it, False
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.level = 0
        p.space_before = Pt(8)
        p.space_after = Pt(4)
        run = p.add_run()
        set_run(run, "•  " + text, size=size, bold=bold, color=DARK)
    return box


def add_title_bar(slide, title, subtitle=None):
    # top accent line
    shape = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.08))  # rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = NAVY
    shape.line.fill.background()
    add_text_box(slide, Inches(0.6), Inches(0.25), Inches(12), Inches(0.55), title, size=26, bold=True, color=NAVY)
    if subtitle:
        add_text_box(slide, Inches(0.6), Inches(0.75), Inches(12), Inches(0.4), subtitle, size=14, color=GRAY)
    # divider
    line = slide.shapes.add_shape(1, Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()


def blank_slide(prs):
    layout = prs.slide_layouts[6]  # blank
    return prs.slides.add_slide(layout)


def add_table(slide, left, top, width, rows, col_widths=None, header=True):
    """rows: list of list of str"""
    n_rows, n_cols = len(rows), len(rows[0])
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, Inches(0.42 * n_rows))
    table = table_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = w
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = p.add_run()
            is_header = header and r == 0
            is_emph = "**" in str(val)
            text = str(val).replace("**", "")
            set_run(run, text, size=13 if not is_header else 13, bold=is_header or is_emph, color=WHITE if is_header else DARK)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            # fill
            fill = cell.fill
            fill.solid()
            if is_header:
                fill.fore_color.rgb = NAVY
            elif r % 2 == 0:
                fill.fore_color.rgb = ROW_ALT
            else:
                fill.fore_color.rgb = WHITE
    return table_shape


def add_footer(slide, page, total=13):
    add_text_box(
        slide, Inches(0.6), Inches(7.15), Inches(10), Inches(0.3),
        f"文本引导医学分割 · 阶段汇报    {page}/{total}",
        size=10, color=GRAY,
    )


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    total = 13

    # ----- P1 Cover -----
    s = blank_slide(prs)
    bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    add_text_box(s, Inches(0.9), Inches(2.0), Inches(11), Inches(1.0),
                 "文本引导医学分割", size=36, bold=True, color=NAVY)
    add_text_box(s, Inches(0.9), Inches(2.9), Inches(11), Inches(0.6),
                 "信息冗余、定位增强与无文本临床设定", size=24, color=DARK)
    add_text_box(s, Inches(0.9), Inches(3.7), Inches(11), Inches(0.5),
                 "文献整理与近期实验汇报  ·  兼谈复现指标偏高问题", size=16, color=GRAY)
    add_text_box(s, Inches(0.9), Inches(5.2), Inches(11), Inches(0.8),
                 "基座：LanGuideMedSeg / SGSeg    数据：QaTa-COV19-v2\n汇报人：________    导师：________", size=14, color=GRAY)
    add_footer(s, 1, total)

    # ----- P2 Agenda -----
    s = blank_slide(prs)
    add_title_bar(s, "承接与本次内容")
    add_text_box(s, Inches(0.6), Inches(1.4), Inches(12), Inches(0.4), "上次主要结论", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.7), Inches(1.85), Inches(11.5), Inches(0.8), [
        "三句提示中，方位信息对分割提升起主导作用；性质、数量贡献很小",
    ], size=16)
    add_text_box(s, Inches(0.6), Inches(2.9), Inches(12), Inches(0.4), "本次汇报", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.7), Inches(3.35), Inches(11.5), Inches(2.2), [
        "对仅方位有效这一现象给出更清楚的解释",
        "对近期相关文献所关注的问题进行归纳",
        "汇报近期实验，并说明指标偏高问题",
    ], size=16)
    add_text_box(s, Inches(0.6), Inches(5.8), Inches(12), Inches(0.6),
                 "回顾（他服消融）：无文本 0.8276 ｜ 性质·数量 ≈0.83 ｜ 方位 0.8897 ｜ 全文 0.8947",
                 size=12, color=GRAY)
    add_footer(s, 2, total)

    # ----- P3 Redundancy conceptual -----
    s = blank_slide(prs)
    add_title_bar(s, "仅方位有效的原因：文本信息冗余", "并非模型刻意忽略前两句，而是三句文本本身存在明显重叠")
    add_table(
        s, Inches(0.6), Inches(1.5), Inches(12.1),
        [
            ["槽位", "内容", "与方位句的关系"],
            ["性质", "感染类型，语义较笼统", "对空间定位约束弱"],
            ["数量", "感染区域个数", "方位中的左右与上中下已隐含区域数量"],
            ["**方位**", "**上中下 × 左右**", "**空间约束最完整，前两句信息大量被覆盖**"],
        ],
        col_widths=[Inches(1.8), Inches(4.2), Inches(6.1)],
    )
    # highlight box
    box = s.shapes.add_shape(1, Inches(0.6), Inches(4.6), Inches(12.1), Inches(1.3))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = LINE
    add_text_box(s, Inches(0.85), Inches(4.8), Inches(11.6), Inches(1.0),
                 "要点：有效信息主要集中在方位句；前两句与之冗余。\n"
                 "因此，继续在完整三句上叠加复杂融合，收益可能有限。更值得关注位置如何表示得更准、无文本时位置从何而来，以及位置错误时如何纠错。",
                 size=15, color=DARK)
    add_footer(s, 3, total)

    # ----- P4 Ablation table -----
    s = blank_slide(prs)
    add_title_bar(s, "消融数据支撑", "论文 Table 3 与官方仓库按相同协议重训（test Dice）")
    add_table(
        s, Inches(1.5), Inches(1.6), Inches(10.3),
        [
            ["文本条件", "论文 Table3", "官方仓库重训"],
            ["无文本", "0.8414", "0.8752"],
            ["性质+数量", "0.8557", "0.8789"],
            ["**仅方位**", "**0.8981**", "**0.9101**"],
            ["全文三句", "0.8978", "0.9087"],
        ],
        col_widths=[Inches(3.4), Inches(3.4), Inches(3.5)],
    )
    add_text_box(s, Inches(0.6), Inches(4.5), Inches(12), Inches(1.2),
                 "相对关系一致：仅方位 ≈ 全文 ≫ 性质+数量 > 无文本。\n"
                 "绝对数值整体偏高，见后文「指标偏高问题」。",
                 size=15, color=DARK)
    add_footer(s, 4, total)

    # ----- P5 SGSeg example -----
    s = blank_slide(prs)
    add_title_bar(s, "SGSeg 对文本的简化", "Ye et al., MICCAI 2024")
    # paper framework figure
    fw = ASSETS / "sgseg_framework.png"
    if fw.exists():
        s.shapes.add_picture(str(fw), Inches(0.5), Inches(1.3), width=Inches(7.4))
    # annotation.json excerpt as editable text (not screenshot)
    code_bg = s.shapes.add_shape(1, Inches(8.05), Inches(1.28), Inches(4.85), Inches(4.10))
    code_bg.fill.solid()
    code_bg.fill.fore_color.rgb = RGBColor(0x28, 0x2C, 0x34)
    code_bg.line.fill.background()
    json_lines = [
        "// annotation.json  节选",
        "{",
        '  "image_path": "mask_covid_2407.png",',
        '  "caption": "unilateral pulmonary',
        "    infection, two infected areas,",
        '    upper middle left lung.",',
        '  "pulmonary_infection": 1,',
        '  "infected_area": 2,',
        '  "pseudo_label": [1, 1, 0, 0, 0, 0]',
        "},",
        "{",
        '  "image_path": "mask_covid_100.png",',
        '  "caption": "bilateral pulmonary',
        "    infection, six infected areas,",
        "    upper middle lower left lung and",
        '    upper middle lower right lung.",',
        '  "pulmonary_infection": 2,',
        '  "infected_area": 6,',
        '  "pseudo_label": [1, 1, 1, 1, 1, 1]',
        "}",
    ]
    box = s.shapes.add_textbox(Inches(8.18), Inches(1.38), Inches(4.60), Inches(3.95))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(json_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        run = p.add_run()
        set_run(run, line, size=10, color=RGBColor(0xE6, 0xE6, 0xE6), font="Consolas")
    add_text_box(
        s, Inches(0.5), Inches(5.55), Inches(12.3), Inches(1.2),
        "右侧为 annotation.json 原文节选：caption 为完整三句，pseudo_label 为左右肺×上中下共 6 维区位标签。"
        "方位描述已覆盖性质与数量信息，自然语言被压缩为区位监督。",
        size=14, color=DARK,
    )
    add_footer(s, 5, total)

    # ----- P6 Two tracks -----
    s = blank_slide(prs)
    add_title_bar(s, "相关工作归纳：两类主要问题")
    # left card
    c1 = s.shapes.add_shape(1, Inches(0.6), Inches(1.5), Inches(5.9), Inches(4.6))
    c1.fill.solid()
    c1.fill.fore_color.rgb = LIGHT_BG
    c1.line.color.rgb = LINE
    add_text_box(s, Inches(0.85), Inches(1.7), Inches(5.4), Inches(0.4), "（1）增强定位", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(0.85), Inches(2.25), Inches(5.4), Inches(3.5), [
        "目标：更准确利用文本中的位置信息",
        "文本 → 区域编码（如 SGSeg 六区）",
        "文本 → 点 / 框 / 粗分割 → SAM",
        "文本特征注入分割网络",
        ("本质：将文本转化为更易利用的位置表示", True),
    ], size=14)
    # right card
    c2 = s.shapes.add_shape(1, Inches(6.8), Inches(1.5), Inches(5.9), Inches(4.6))
    c2.fill.solid()
    c2.fill.fore_color.rgb = LIGHT_BG
    c2.line.color.rgb = LINE
    add_text_box(s, Inches(7.05), Inches(1.7), Inches(5.4), Inches(0.4), "（2）无文本与临床约束", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(7.05), Inches(2.25), Inches(5.4), Inches(3.5), [
        "临床常先完成分割，再生成报告",
        "推理阶段不一定具备可用文本",
        "SGSeg：训练用 GT 文本，推理自生成引导",
        "本工作此前亦考虑由 agent 补充文本",
        "SGSeg 无外部文本 QaTa Dice ≈ 0.874",
    ], size=14)
    add_footer(s, 6, total)

    # ----- P7 No-text paradox -----
    s = blank_slide(prs)
    add_title_bar(s, "无文本路线的局限", "以生成文本填补缺失文本，存在明显问题")
    add_bullets(s, Inches(0.6), Inches(1.4), Inches(7.2), Inches(2.4), [
        "生成准确文本要求先识别感染特征，与直接无文本分割本质接近，问题容易绕回原点",
        "现有模型训练阶段长期依赖文本，缺少无文本条件下的分割能力",
        "生成文本的准确性缺乏可靠的评判与纠错机制",
    ], size=15)
    if FAIL_IMG.exists():
        s.shapes.add_picture(str(FAIL_IMG), Inches(8.0), Inches(1.35), width=Inches(4.7))
        add_text_box(s, Inches(8.0), Inches(4.55), Inches(4.7), Inches(0.5),
                     "SGSeg 失败例：生成文本位置错误 → Dice=0", size=11, color=GRAY)
    add_text_box(s, Inches(0.6), Inches(4.2), Inches(7.2), Inches(0.4),
                 "可选对照：agent_refined ≈ 0.719 ｜ 本机 gt_text 上界 ≈ 0.839", size=12, color=GRAY)
    add_text_box(s, Inches(0.6), Inches(5.0), Inches(12), Inches(0.4),
                 "可讨论：临床应用中，分割结果最需要提供哪些信息（侧别、范围、数量、边界等）。",
                 size=14, color=DARK)
    add_footer(s, 7, total)

    # ----- P8 Training ideas -----
    s = blank_slide(prs)
    add_title_bar(s, "可行思路（设想，待讨论）", "更宜在训练阶段引入针对性设计；推理期 agent 可作为对照")
    add_table(
        s, Inches(0.8), Inches(1.7), Inches(11.7),
        [
            ["方向", "说明"],
            ["文本随机丢弃 / 部分遮挡", "降低对完整提示的依赖，强化视觉定位"],
            ["图像 → 文本辅助学习", "逼近「看图识区位」能力"],
            ["引入错误文本样本", "提高纠错能力与鲁棒性"],
            ["推理期 agent（对照）", "不宜单独作为主要创新点"],
        ],
        col_widths=[Inches(4.2), Inches(7.5)],
    )
    add_footer(s, 8, total)

    # ----- P9 SAM -----
    s = blank_slide(prs)
    add_title_bar(s, "SAM 相关", "目前尚无明确的技术路线")
    add_bullets(s, Inches(0.7), Inches(1.6), Inches(11.5), Inches(3.5), [
        "文本引导接入 SAM 时，通常需先将文本转化为点、框或粗分割",
        "已有工作涉及正负点提示与课程学习等（如 PPT, CVPR 2024；Prompt-RIS；Location-Aware）",
        "拟先完成相关文献整理，暂不急于开展实验",
    ], size=16)
    add_footer(s, 9, total)

    # ----- P10 Metrics high -----
    s = blank_slide(prs)
    add_title_bar(s, "指标偏高问题", "需单独说明，原因尚未明确")
    warn = s.shapes.add_shape(1, Inches(0.6), Inches(1.4), Inches(12.1), Inches(1.1))
    warn.fill.solid()
    warn.fill.fore_color.rgb = WARN_BG
    warn.line.color.rgb = ACCENT
    add_text_box(s, Inches(0.85), Inches(1.55), Inches(11.6), Inches(0.85),
                 "当前重训 Dice 常达到 0.90～0.91，高于论文 0.8978，也高于早期约 0.89 的结果。\n"
                 "相对关系仍成立，但绝对数值存在系统性偏高。",
                 size=15, bold=True, color=DARK)
    add_table(
        s, Inches(1.5), Inches(2.8), Inches(10.3),
        [
            ["来源", "Dice（约）"],
            ["论文 Our Method", "0.8978"],
            ["早期他服记录", "≈ 0.8947"],
            ["本机 / 官方仓库重训", "≈ 0.90–0.91"],
        ],
        col_widths=[Inches(5.5), Inches(4.8)],
    )
    add_text_box(s, Inches(0.6), Inches(5.3), Inches(12.1), Inches(1.2),
                 "官方原始仓库重跑趋势一致，难以归因于本仓库代码改动。\n"
                 "需要确定：继续排查偏差来源，或调整评价与对比方式（相对提升、少数据、无文本设定）后再推进后续工作。",
                 size=15, color=DARK)
    add_footer(s, 10, total)

    # ----- P11 Recent experiments -----
    s = blank_slide(prs)
    add_title_bar(s, "近期实验（择要）")
    add_bullets(s, Inches(0.6), Inches(1.4), Inches(7.3), Inches(4.5), [
        "官方仓库 Table3 重训：无文本 0.875｜性质+数量 0.879｜仅方位 0.910｜全文 0.909。相对趋势支持方位主导与信息冗余，绝对数值偏高。",
        "少数据（25%）：gran_loc 0.9002 vs gran_notext 0.8631（Δ≈0.037），方位相对无文本的差距仍然存在。",
        "SGSeg：生成文本位置错误时分割随之失败；方法在文本正确时表现正常，瓶颈在文本对错。",
        "其他改动（分层注入、sized、stage4、肺区、CXAS 等）多数未明显超过约 0.91 的最好结果；文本完整且正确时继续刷点空间有限。",
    ], size=14)
    if MID_IMG.exists():
        s.shapes.add_picture(str(MID_IMG), Inches(8.1), Inches(1.45), width=Inches(4.6))
        add_text_box(s, Inches(8.1), Inches(4.7), Inches(4.6), Inches(0.4),
                     "SGSeg 中等结果例（Dice≈0.87）", size=11, color=GRAY)
    add_text_box(s, Inches(0.6), Inches(6.3), Inches(12), Inches(0.4),
                 "rich_pct100 ≈ 0.9122 为当前高点附近参考。", size=12, color=GRAY)
    add_footer(s, 11, total)

    # ----- P12 Discussion -----
    s = blank_slide(prs)
    add_title_bar(s, "拟讨论的问题")
    add_bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.5), [
        "后续工作应优先提升位置表示与利用，还是优先研究训练阶段的弱文本 / 抗错文本？",
        "若有效监督主要对应有限区位标签，是否仍有必要围绕完整三句设计复杂融合？",
        "指标偏高问题应优先查清原因，还是先调整评价协议？",
        "SAM 正负点一类方法现阶段是否值得投入？",
    ], size=17)
    add_footer(s, 12, total)

    # ----- P13 Thanks -----
    s = blank_slide(prs)
    bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    add_text_box(s, Inches(0.9), Inches(2.4), Inches(11), Inches(0.7),
                 "谢谢老师，请批评指正", size=32, bold=True, color=NAVY)
    add_text_box(s, Inches(0.9), Inches(3.4), Inches(11), Inches(1.2),
                 "本次希望确认：信息冗余解释是否成立；后续主线如何取舍；\n指标偏高问题如何处理。",
                 size=16, color=GRAY)
    add_footer(s, 13, total)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    build()
