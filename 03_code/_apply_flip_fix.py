# -*- coding: utf-8 -*-
"""一次性脚本：把两篇文稿中 A8 优于 B2 的旧结论，按新口径如实改写。
整段 <w:t> 文本精确替换，逐条断言命中；不备份。
新口径：A8−B2 = −0.0077 [−0.0107, −0.0047]，浓雾/轻雾/雪 B2 显著更优，雨天不显著。
成因：旧版 s08 漏读 B2 测试期 prefilter，压低了 B2；修正后 B2 反超。
"""
import zipfile, os

OLD = "E:/大三/论文2"
DA = "−0.0077"
CI = "[−0.0107, −0.0047]"
CI_CN = "[−0.0107,−0.0047]"

EN = [
    ("Under the same backbone and protocol, end-to-end soft weighting (A8, 0.2093) significantly outperforms two-stage hard deletion (B2) with a paired difference of +0.0072 [0.0039, 0.0107], the first such quantitative comparison.",
     "Under the same backbone and protocol, end-to-end soft weighting (A8, 0.2093) does not outperform two-stage hard deletion (B2): after correcting the test-time filtering of B2, the paired difference reverses to " + DA + " " + CI + ", with B2 significantly better in dense fog, light fog and snow (rain not significant) — the first such quantitative comparison."),
    ("the first same-backbone quantitative comparison of end-to-end soft weighting against two-stage hard deletion (A8 vs B2, paired difference +0.0072 [0.0039, 0.0107])",
     "the first same-backbone quantitative comparison of end-to-end soft weighting against two-stage hard deletion (A8 vs B2, paired difference " + DA + " " + CI + " after correcting the B2 test-time filter — a negative result for soft weighting)"),
    ("It is worth emphasizing that end-to-end uncertainty soft weighting shows a stable positive advantage over two-stage hard deletion under the same backbone and protocol: the no-WADS variant A8 achieves a three-seed paired difference of +0.0072 on the dense-fog test set, with 95% bootstrap CI [0.0039, 0.0107] excluding zero (reproducible in one command via compute_ci.py). This is the most direct method-level positive result of this paper-when point-wise denoising requiring noise-level annotations is hard to establish, soft-weighting segmentation results by the auxiliary head confidence outperforms the classic two-stage paradigm of \"hard-delete noise then segment\". This conclusion is limited to our same-backbone same-protocol setting and is not extrapolated as soft weighting universally outperforming two-stage methods; the four-weather overall comparison is shown in Fig. 2.",
     "It is worth emphasizing that, under the same backbone and protocol, end-to-end uncertainty soft weighting does not show an advantage over two-stage hard deletion once the evaluation protocol is corrected. The earlier reported positive difference for A8 was an artifact of the B2 evaluation omitting its test-time statistical filter (the training config specifies prefilter=true). After re-evaluating B2 with the filter applied, the no-WADS variant A8 yields a three-seed paired difference of " + DA + " on the dense-fog test set, with 95% bootstrap CI " + CI + " excluding zero in the negative direction (reproducible via compute_ci.py); the same reversal holds in light fog and snow, while rain is not significant. We report this negative result as obtained: with the filter applied on both sides, the classic two-stage paradigm of \"statistical filtering then segment\" is not worse than soft weighting in our setting. This conclusion is limited to our same-backbone same-protocol setting and is not extrapolated as a general claim; the four-weather overall comparison is shown in Fig. 2."),
    ("Removing WADS data mixing (A8) performs best in the ablation matrix: significantly better than B2 (Δ+0.0072, paired CI excluding zero) and still significantly below B1.",
     "Removing WADS data mixing (A8) performs best among the proposed ablation variants: after correcting the B2 test-time filter it is no longer better than B2 (Δ" + DA + ", paired CI excluding zero in the negative direction) and remains significantly below B1."),
    ("reports three positive findings: (i) same-backbone end-to-end soft weighting significantly outperforms two-stage hard deletion (paired Δ+0.0072, 95% CI [0.0039, 0.0107]);",
     "reports the following findings: (i) same-backbone end-to-end soft weighting does not outperform two-stage hard deletion after correcting the B2 test-time filter (paired Δ" + DA + ", 95% CI " + CI + "; a negative result we report as obtained);"),
]

CN = [
    ("本文最优变体 A8（0.2093）在同骨干同协议下显著优于统计滤波两阶段方法（配对差 +0.0072）",
     "在修正 B2 测试期滤波口径后，本文最优变体 A8（0.2093）并未优于统计滤波两阶段方法（配对差 " + DA + "，浓雾/轻雾/雪三天气 B2 显著更优，雨天不显著）"),
    ("while the best proposed variant A8 (0.2093) significantly outperforms the two-stage statistical-filter baseline under the same backbone and protocol (+0.0072 paired difference).",
     "while, after correcting the B2 test-time filter, the best proposed variant A8 (0.2093) does not outperform the two-stage statistical-filter baseline under the same backbone and protocol (" + DA + " paired difference, a negative result)."),
    ("以及同骨干同协议下端到端软加权相对两阶段硬删除的首次定量优势证据（A8 vs B2，配对差 +0.0072 [0.0039,0.0107]）",
     "以及同骨干同协议下端到端软加权相对两阶段硬删除的首次定量对比证据（A8 vs B2，修正 B2 测试滤波口径后配对差 " + DA + " " + CI_CN + "，为软加权的阴性结果）"),
    ("需要强调的是，同骨干、同协议下端到端不确定度软加权相对统计滤波两阶段硬删除存在稳定的正面优势：去 WADS 变体 A8 在浓雾测试集的三种子配对差为 +0.0072，95% bootstrap CI [0.0039,0.0107] 不含零（脚本 compute_ci.py 可一键复现）。这是本文方法层面最直接的正面结论——在需噪声级标注的逐点去噪路线难以成立时，以副头置信度对分割结果软加权，优于\"先硬删除噪声再分割\"的经典两阶段范式。该结论限定于本文同骨干同协议设定，不外推为软加权普遍优于两阶段方法；四天气整体对比如图2所示。",
     "需要强调的是，同骨干、同协议下端到端不确定度软加权相对统计滤波两阶段硬删除并不存在优势。此前报告的 A8 正面优势是 B2 评估时漏做测试期统计滤波所致（训练 config 指定 prefilter=true）：对 B2 补做测试期滤波后，去 WADS 变体 A8 在浓雾测试集的三种子配对差为 " + DA + "，95% bootstrap CI " + CI_CN + " 不含零且方向为负（脚本 compute_ci.py 可一键复现）；轻雾、雪同向显著，雨天不显著。这是本文如实报告的阴性结果：在双方均施加滤波的公平口径下，\"先统计滤波再分割\"的经典两阶段范式并不劣于软加权。该结论限定于本文同骨干同协议设定，不外推为软加权普遍劣于两阶段方法；四天气整体对比如图2所示。"),
    ("去 WADS 数据混合（A8）在消融矩阵中表现最优：显著优于 B2（Δ+0.0072，配对 CI 不含零）、仍显著低于 B1。",
     "去 WADS 数据混合（A8）在本文各消融变体中表现最优：修正 B2 测试滤波口径后不再优于 B2（Δ" + DA + "，配对 CI 不含零且方向为负）、仍显著低于 B1。"),
    ("给出端到端软加权相对两阶段硬删除的定量对比，",
     "给出端到端软加权相对两阶段硬删除的定量对比（修正口径后为阴性结果），"),
]

def apply(fn, pairs):
    z = zipfile.ZipFile(fn)
    names = z.namelist()
    data = {n: z.read(n) for n in names}
    infos = {i.filename: i for i in z.infolist()}
    z.close()
    xml = data['word/document.xml'].decode('utf-8')
    for old, new in pairs:
        cnt = xml.count(old)
        assert cnt == 1, f"{fn}: 期望命中1次, 实际{cnt}次: {old[:55]}"
        xml = xml.replace(old, new)
        print(f"  OK  {old[:42]}...")
    data['word/document.xml'] = xml.encode('utf-8')
    tmp = fn + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zo:
        for n in names:
            zo.writestr(infos[n], data[n])
    os.replace(tmp, fn)
    print(f"  写入 {fn}\n")

apply(os.path.join(OLD, "正稿（英文）.docx"), EN)
apply(os.path.join(OLD, "正稿（中文）.docx"), CN)
print("全部完成")
