"""
基于模型输出与关键临床阈值的「健康管理 / 就医导向」说明文案。
仅用于课程演示：不提供诊断、不开药、不替代医生面诊。
"""
from __future__ import annotations


def build_health_recommendations(
    row: dict[str, float],
    pred_positive: int,
    proba_positive: float,
) -> list[str]:
    """返回中文建议列表（普适性表述，不涉及具体药品与剂量）。"""
    lines: list[str] = []

    if proba_positive >= 0.62 or pred_positive == 1:
        lines.append(
            "【风险解读】在当前演示模型下，综合指标更偏向「需重点关注」一侧（"
            f"病变阳性概率约 {proba_positive:.1%}）。**这不等于已确诊心脏病**。"
        )
        lines.append(
            "【就医建议】建议尽快到**正规医院心血管内科/心内科**就诊，向医生说明症状与检查结果，"
            "由医生决定是否需要心电图、心脏彩超、运动负荷试验或冠脉影像等进一步评估。"
        )
    elif proba_positive >= 0.38:
        lines.append(
            f"【风险解读】模型给出的可疑度为中等（约 {proba_positive:.1%}），需结合症状与其他检查综合判断。"
        )
        lines.append(
            "【就医建议】建议在数周内预约**心内科或全科门诊**随访，完善血压、血脂、血糖等基础评估。"
        )
    else:
        lines.append(
            f"【风险解读】在当前训练数据与特征下，模型显示相对偏低风险（约 {proba_positive:.1%} 提示需关注侧）。"
            "模型存在误差，不能排除个体差异。"
        )
        lines.append(
            "【健康管理】保持**每年常规体检**；若出现胸痛、胸闷、明显气促、晕厥等，应及时就医。"
        )

    age = float(row.get("age", 0))
    sbp = float(row.get("trestbps", 0))
    chol = float(row.get("chol", 0))
    exang = int(float(row.get("exang", 0)))
    thalach = float(row.get("thalach", 999))

    if age >= 55:
        lines.append(
            "【年龄因素】中老年人群心血管事件基线风险更高，即使模型分数不高，也应坚持血压、血脂、血糖管理。"
        )
    if sbp >= 140:
        lines.append(
            "【血压】静息血压读数处于偏高区间：建议**低盐饮食**、控制体重、规律睡眠；是否启动或调整降压治疗**必须由医生决定**。"
        )
    if chol >= 240:
        lines.append(
            "【血脂】胆固醇读数偏高：建议减少油炸与动物脂肪摄入，增加膳食纤维与有氧运动；**调脂方案遵医嘱**。"
        )
    if exang == 1:
        lines.append(
            "【运动相关】记录到「运动诱发心绞痛」倾向信息：避免在无医疗监护下剧烈冲刺运动；活动以不诱发明显不适为度。"
        )
    if thalach < 120 and age >= 40:
        lines.append(
            "【运动耐量】最大心率（运动负荷相关指标）偏低需结合临床解释，建议就诊时告知医生以便安排合适检查。"
        )

    lines.append(
        "【生活方式共性建议】戒烟限酒、每周适度有氧运动、控制体重与腰围、减轻精神压力；合并糖尿病者需同时管理血糖。"
    )
    return lines
