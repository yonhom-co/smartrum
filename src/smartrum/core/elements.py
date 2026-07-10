"""元素谱线数据库：xraylib 封装 + 缓存 + 候选查询 + 归属。

xraylib 4.x API：
- LineEnergy(Z, XRAYLIB.KA1_LINE) → keV
- RadRate(Z, line) → 跃迁概率（相对）
- FluorYield(Z, KSHELL) → 荧光产额
- EdgeEnergy(Z, KSHELL) → 吸收边能量 keV
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import xraylib

from smartrum.config import get_settings
from smartrum.models import Confidence, ElementAssignment, Peak

# 元素符号 ↔ 原子序数
_ELEMENTS = [
    (i, xraylib.AtomicNumberToSymbol(i)) for i in range(1, 100)
]
_Z_BY_SYM = {sym: z for z, sym in _ELEMENTS}
_SYM_BY_Z = {z: sym for z, sym in _ELEMENTS}

# 我们关心的谱线（macro → 显示名）
_LINES_K = [
    (xraylib.KA1_LINE, "Ka1"),
    (xraylib.KA2_LINE, "Ka2"),
    (xraylib.KB1_LINE, "Kb1"),
    (xraylib.KB2_LINE, "Kb2"),
]
_LINES_L = [
    (xraylib.LA1_LINE, "La1"),
    (xraylib.LA2_LINE, "La2"),
    (xraylib.LB1_LINE, "Lb1"),
    (xraylib.LB2_LINE, "Lb2"),
    (xraylib.LG1_LINE, "Lg1"),
]

# 反查：显示名 → xraylib 线宏（FP 反演用：归属的 line 字符串 → 宏）
_LINE_NAME_TO_MACRO = {name: macro for macro, name in _LINES_K + _LINES_L}


def line_name_to_macro(name: str) -> int | None:
    """谱线显示名（Ka1/Kb1/La1…）→ xraylib 线宏；未知返回 None。"""
    if not name:
        return None
    return _LINE_NAME_TO_MACRO.get(name.strip().capitalize())


def symbol_to_z(symbol: str) -> int:
    s = symbol.strip().capitalize()
    if s not in _Z_BY_SYM:
        raise KeyError(f"未知元素: {symbol}")
    return _Z_BY_SYM[s]


def z_to_symbol(z: int) -> str:
    return _SYM_BY_Z[z]


def line_energy(z: int, line_macro: int) -> float:
    """理论谱线能量 (keV)。"""
    return float(xraylib.LineEnergy(z, line_macro))


def line_probability(z: int, line_macro: int) -> float:
    """相对跃迁概率 (RadRate)，无纲。"""
    return float(xraylib.RadRate(z, line_macro))


def fluorescent_yield(z: int, shell: int = xraylib.K_SHELL) -> float:
    """荧光产额。"""
    return float(xraylib.FluorYield(z, shell))


def edge_energy(z: int, shell: int = xraylib.K_SHELL) -> float:
    return float(xraylib.EdgeEnergy(z, shell))


# --------------------------------------------------------------------------- #
# 缓存表：常用元素 K/L 系，写入 data/reference/lines.json
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _build_lines_table() -> list[dict]:
    """构建 Z=11(Na)~92(U) 的 Kα/Kβ/Lα/Lβ/Lγ 查找表并落盘缓存。"""
    rows: list[dict] = []
    for z in range(11, 93):
        sym = z_to_symbol(z)
        for macro, name in _LINES_K:
            try:
                e = line_energy(z, macro)
                p = line_probability(z, macro)
            except Exception:
                continue
            if e > 0 and p > 0:
                rows.append(
                    {"z": z, "symbol": sym, "line": name, "series": "K",
                     "kev": round(e, 4), "prob": round(p, 5)}
                )
        for macro, name in _LINES_L:
            try:
                e = line_energy(z, macro)
                p = line_probability(z, macro)
            except Exception:
                continue
            if e > 0 and p > 0:
                rows.append(
                    {"z": z, "symbol": sym, "line": name, "series": "L",
                     "kev": round(e, 4), "prob": round(p, 5)}
                )
    return rows


def ensure_lines_cache() -> Path:
    """把查找表写到 data/reference/lines.json（幂等），返回路径。"""
    s = get_settings()
    s.reference_dir.mkdir(parents=True, exist_ok=True)
    p = s.reference_dir / "lines.json"
    if not p.exists():
        rows = _build_lines_table()
        p.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    return p


def load_lines_table() -> list[dict]:
    """读 lines.json（退化兜底：若 xraylib 不可用可手填此文件）。"""
    p = ensure_lines_cache()
    return json.loads(p.read_text(encoding="utf-8"))


def candidate_lines(
    emin_kev: float, emax_kev: float, prefer_series: tuple[str, ...] = ("K", "L")
) -> list[dict]:
    """给定能量区间返回候选谱线（升序），按 series 过滤。

    返回每条: {z,symbol,line,series,kev,prob}
    """
    rows = load_lines_table()
    out = [r for r in rows if emin_kev <= r["kev"] <= emax_kev and r["series"] in prefer_series]
    out.sort(key=lambda r: r["kev"])
    return out


def nearest_line(energy_kev: float, tol_kev: float = 0.15) -> Optional[dict]:
    """找离给定能量最近的谱线（在 tol 内），K 系优先。"""
    cands = candidate_lines(energy_kev - 1.0, energy_kev + 1.0)
    if not cands:
        return None
    for series in ("K", "L"):
        best = None
        bestd = 1e9
        for r in cands:
            if r["series"] != series:
                continue
            d = abs(r["kev"] - energy_kev)
            if d < bestd:
                bestd, best = d, r
        if best is not None and bestd <= tol_kev:
            return best
    # 退而求其次：全 series 最近
    best = min(cands, key=lambda r: abs(r["kev"] - energy_kev))
    return best if abs(best["kev"] - energy_kev) <= tol_kev else None


# --------------------------------------------------------------------------- #
# 元素归属
# --------------------------------------------------------------------------- #
def _companion_line(z: int, series: str) -> Optional[tuple[str, float, float]]:
    """返回该元素同系列的伴线用于自洽校验：K→(Kb1 vs Ka1 比例)，L→(Lb1 vs La1)。"""
    try:
        if series == "K":
            return (
                "Kb1",
                line_energy(z, xraylib.KB1_LINE),
                line_probability(z, xraylib.KB1_LINE)
                / max(line_probability(z, xraylib.KA1_LINE), 1e-9),
            )
        if series == "L":
            return (
                "Lb1",
                line_energy(z, xraylib.LB1_LINE),
                line_probability(z, xraylib.LB1_LINE)
                / max(line_probability(z, xraylib.LA1_LINE), 1e-9),
            )
    except Exception:
        return None
    return None


def _l_line_fingerprint(
    z: int,
    peaks_by_e: list[Peak],
    lines: list[dict],
    offset: float = 0.0,
    tol: float = 0.15,
) -> tuple[bool, str]:
    """检查元素 z 的 L 线系在峰列表中是否按理论比例出现（多线指纹）。

    用于 K/L 歧义区裁决：高 Z 元素若真实存在，其 La1/Lb1/Lg1/Lb2 会按理论
    RadRate 比例同时出现。要求主线 La1 检出 + 至少 2 条伴线强度比落在理论
    ×[0.2, 1.8] 内（即 La1+≥2 伴线=≥3 条 L 线自洽），才判指纹成立。
    （保护纯 K 元素不被误判为 L）。

    主线/伴线均用 tol 容差（严于 _check_consistency 的 tol×1.8，降低密集谱假阳性）。
    """
    try:
        la1_e = line_energy(z, xraylib.LA1_LINE)
        la1_p = line_probability(z, xraylib.LA1_LINE)
    except Exception:
        return False, "无 La1"
    if la1_p <= 0:
        return False, "La1 概率为 0"

    ftol = min(tol, 0.12)  # 限匹配窗，防大 fwhm 宽峰 tol 失控致密集谱假阳性
    la1_peak = _nearest_peak_at(peaks_by_e, la1_e + offset, ftol)
    if la1_peak is None or la1_peak.height <= 0:
        return False, "La1 未检出"
    # La1 主线峰若被强 K 自洽占用(Kβ 检出)，则属 K 元素，不算 L 的 La1
    # (防止 Ca Kα 3.69 被误当 Te La1 3.77、Fe Kα 6.40 被误当 Dy La1 6.49)
    la1_k = _best_match(la1_peak.center_kev - offset, ftol, lines, "K")
    if la1_k is not None and _k_beta_confirmed(
        la1_k["z"], la1_peak, peaks_by_e, ftol, offset
    ):
        return False, "La1 峰为强 K 自洽"

    companions = [
        ("Lb1", xraylib.LB1_LINE),
        ("Lb2", xraylib.LB2_LINE),
        ("Lg1", xraylib.LG1_LINE),
        ("La2", xraylib.LA2_LINE),
    ]
    matched = 0
    names: list[str] = []
    for name, macro in companions:
        try:
            e = line_energy(z, macro)
            p = line_probability(z, macro)
        except Exception:
            continue
        if p <= 0 or e <= 0:
            continue
        pk = _nearest_peak_at(peaks_by_e, e + offset, ftol)
        if pk is None or pk.height <= 0:
            continue
        # 避免伴线匹配到主线自身（La2 离 La1 近时可能落到同一峰）
        if pk is la1_peak:
            continue
        ratio_theory = p / la1_p
        ratio_obs = pk.height / la1_peak.height
        lo, hi = ratio_theory * 0.2, ratio_theory * 1.8
        if lo <= ratio_obs <= hi:
            matched += 1
            names.append(name)
    ok = matched >= 2
    return ok, f"La1+{'+'.join(names) if names else '无'}伴线自洽({matched}, 需≥2)"


def _k_beta_confirmed(
    z: int, pk: Peak, peaks_by_e: list[Peak], tol: float, offset: float = 0.0
) -> bool:
    """K 候选的 Kβ1 伴线是否检出且强度比自洽（强 K 证据）。

    主量 K 元素(Fe/Ca/…)的 Kβ 伴线应检出且 Kβ/Kα≈0.13(±80%)。Kβ 检出且自洽
    -> 强 K，优先于 L 候选（护 Fe/Ca 不被 L 线簇误抢）；Kβ 未检出(孤 K 峰，
    可能是 L 线误判)-> 弱 K，交 L 多线指纹裁决。伴线窗用 tol（非 tol×1.8）
    避免抓到邻元素峰（如 Ge Kβ 10.98 误抓 Bi Lα 10.75）。
    """
    try:
        kb_e = line_energy(z, xraylib.KB1_LINE)
        ka_p = line_probability(z, xraylib.KA1_LINE)
        kb_p = line_probability(z, xraylib.KB1_LINE)
    except Exception:
        return False
    if ka_p <= 0 or pk.height <= 0:
        return False
    kb_peak = _nearest_peak_at(peaks_by_e, kb_e + offset, tol * 1.8)
    if kb_peak is None or kb_peak.height <= 0:
        return False  # Kβ 未检出 -> 弱 K
    ratio_theory = kb_p / ka_p
    ratio_obs = kb_peak.height / pk.height
    lo, hi = ratio_theory * 0.2, ratio_theory * 1.8
    return lo <= ratio_obs <= hi


def estimate_energy_offset(peaks: list[Peak], max_offset: float = 0.3) -> float:
    """全局能量轴 offset 校准（U#1 配套）。

    强峰多落在已知谱线上，存在统一偏移时（gain/offset 校准误差），
    用最强若干峰到其最近已知谱线的偏移做加权中位数估计。

    Returns:
        offset (keV)：建议把 peak.center_kev 减去该值再归属。
        0.0 表示无系统偏移或估计不可靠。
    """
    if not peaks:
        return 0.0
    strong = sorted(peaks, key=lambda p: -p.height)[:8]
    deltas = []
    weights = []
    for pk in strong:
        # 用稍宽容差找最近线，再算 delta
        cand = nearest_line(pk.center_kev, tol_kev=0.30)
        if cand is None:
            continue
        d = pk.center_kev - cand["kev"]
        if abs(d) <= max_offset:
            deltas.append(d)
            weights.append(pk.height)
    if len(deltas) < 2:
        return 0.0
    deltas = np.array(deltas)
    weights = np.array(weights)
    # 加权中位数
    order = np.argsort(deltas)
    cw = np.cumsum(weights[order])
    half = cw[-1] / 2.0
    med = deltas[order][np.searchsorted(cw, half)]
    return float(med)


def assign_elements(
    peaks: list[Peak],
    tol_kev: Optional[float] = None,
    energy_uncalibrated: bool = False,
    calibrate_offset: bool = True,
) -> tuple[list[ElementAssignment], list[Peak], float]:
    """对峰列表做元素归属。

    U#3：归属前先剔除假峰（pile-up / escape），返回 (assignments, artifact_peaks, offset)。
    匹配规则：先做全局能量 offset 校准、K 系优先、Kα/Kβ 强度比自洽、单线弱峰降级 tentative。

    Args:
        tol_kev: 匹配容差，默认 max(0.05, 0.5*FWHM)。
        energy_uncalibrated: 能量轴可疑时放大容差 ×2。
        calibrate_offset: 是否先估计全局能量 offset 并应用。

    Returns:
        (assignments, artifacts, offset_kev)
    """
    if not peaks:
        return [], [], 0.0

    # —— 全局能量 offset 校准（应用后做归属，原始峰位不改）—— #
    offset = estimate_energy_offset(peaks) if calibrate_offset else 0.0

    # —— U#3：假峰剔除（保守，只剔确证的 escape/pile-up）—— #
    real_peaks, artifacts = _strip_artifacts(peaks)

    # 候选线
    emin = min(p.center_kev for p in real_peaks) - 1.0
    emax = max(p.center_kev for p in real_peaks) + 1.0
    all_lines = candidate_lines(emin, emax)
    peaks_by_e = sorted(real_peaks, key=lambda p: p.center_kev)

    assignments: list[ElementAssignment] = []
    for pk in real_peaks:
        fwhm = pk.fwhm_kev if pk.fwhm_kev > 0 else 0.15
        tol = (tol_kev or max(0.05, 0.5 * fwhm)) * (2.0 if energy_uncalibrated else 1.0)

        e_cal = pk.center_kev - offset  # 校准后能量用于匹配

        # K 系优先。在 K 系内：若峰强（snr 高），优先 Kα（Kα 强度是 Kβ 的 5–7 倍，
        # 强峰匹配到 Kβ 多半是邻元素 Kα 误判）；仅当峰弱且明显是某元素 Kβ 伴线时才取 Kβ。
        chosen, series = _choose_line(e_cal, tol, all_lines, pk, peaks_by_e, offset)

        if chosen is None:
            assignments.append(
                ElementAssignment(
                    peak_idx=pk.index,
                    element="",
                    confidence=Confidence.UNASSIGNED,
                    note="无候选谱线",
                )
            )
            continue

        z = chosen["z"]
        # 自洽校验：找伴线峰（用校准后能量）
        consistency, consist_note = _check_consistency(
            pk, z, series, peaks_by_e, tol, offset
        )

        # 置信度判定：snr + 自洽
        if pk.snr >= 20 and consistency:
            conf = Confidence.CONFIRMED
        elif pk.snr >= 10:
            conf = Confidence.CONFIRMED if consistency else Confidence.TENTATIVE
        elif pk.snr >= 5:
            conf = Confidence.TENTATIVE
        else:
            conf = Confidence.TENTATIVE

        assignments.append(
            ElementAssignment(
                peak_idx=pk.index,
                element=chosen["symbol"],
                line=chosen["line"],
                theoretical_kev=chosen["kev"],
                delta_kev=round(e_cal - chosen["kev"], 4),
                confidence=conf,
                consistency_ok=consistency,
                note=(f"offset={offset:+.3f}; " if abs(offset) > 1e-4 else "") + consist_note,
            )
        )

    return assignments, artifacts, offset



def _best_match(
    energy: float, tol: float, lines: list[dict], series: str
) -> Optional[dict]:
    cands = [r for r in lines if r["series"] == series]
    if not cands:
        return None
    best = min(cands, key=lambda r: abs(r["kev"] - energy))
    return best if abs(best["kev"] - energy) <= tol else None


def _choose_line(
    energy: float,
    tol: float,
    lines: list[dict],
    pk: Peak,
    peaks_by_e: list[Peak],
    offset: float,
) -> tuple[Optional[dict], Optional[str]]:
    """K 系优先，K 系内 Kα 优先于 Kβ（结合峰强度自洽）。

    规则：
    1. 在容差内找所有 K 系候选，按能量距离排序。
    2. 若峰强（snr>=10）：
       - 优先 Kα 候选；
       - 若最近的是 Kβ（Ka1/Ka2），检查该元素 Kα 是否已作为更强的峰存在——
         若存在，则本峰是 Kβ 伴线（合理）；否则倾向认为是邻元素 Kα 误判，
         在 toler 内重搜 Kα。
    3. K/L 歧义裁决：容差内有 L 候选时，对最近 L 候选做 L 多线指纹
       (_l_line_fingerprint)；La1+伴线按比例自洽则偏向 L，否则用 K
       （修 Au L->Ge/Bi/Pt、稀土 L->Ti/V/Cr 的系统性误归）。
    4. K 系无候选再退到 L 系（最近）。
    """
    k_cands = [r for r in lines if r["series"] == "K" and abs(r["kev"] - energy) <= tol]
    k_cands.sort(key=lambda r: abs(r["kev"] - energy))

    k_choice: Optional[dict] = None
    if k_cands:
        ka = [c for c in k_cands if c["line"] in ("Ka1", "Ka2")]

        if pk.snr >= 10 and ka:
            # 强峰优先 Kα
            k_choice = ka[0]
        else:
            # 弱峰或无 Kα 候选：取最近的 K 系；若是 Kβ，验证伴线
            nearest = k_cands[0]
            if nearest["line"] in ("Kb1", "Kb2") and pk.snr >= 10:
                # 检查该元素 Kα 是否作为更强峰存在（说明本峰确是 Kβ 伴线）
                z = nearest["z"]
                try:
                    ka_kev = line_energy(z, xraylib.KA1_LINE) + offset
                except Exception:
                    ka_kev = None
                if ka_kev is not None:
                    ka_peak = _nearest_peak_at(peaks_by_e, ka_kev, tol * 2.0)
                    if ka_peak is not None and ka_peak.height >= pk.height:
                        k_choice = nearest  # 确为 Kβ 伴线
                # 否则若有 Kα 候选更可信
                if k_choice is None and ka:
                    k_choice = ka[0]
            if k_choice is None:
                k_choice = nearest

    # -- K/L 歧义裁决：严格条件，Kβ 强自洽优先 -- #
    # 仅当 K 候选是孤 Kα（Kβ 未自洽）且某 L 候选 La1 主线就在当前峰（防 K 主峰
    # 被误当 La1）+ L 多线指纹自洽时才偏 L。Kβ 自洽的 K 主峰(Fe/Ca)、Kβ 候选、
    # La1 远离当前峰的 L 候选均不触发 -> 保护真实谱定量不被 L 线簇稀释。
    l_cands = [r for r in lines if r["series"] == "L" and abs(r["kev"] - energy) <= tol]
    if l_cands:
        l_cands.sort(key=lambda r: abs(r["kev"] - energy))
        if k_choice is not None:
            if k_choice["line"] in ("Ka1", "Ka2") and not _k_beta_confirmed(
                k_choice["z"], pk, peaks_by_e, tol, offset
            ):
                for l_cand in l_cands:
                    z_l = l_cand["z"]
                    try:
                        la1_e = line_energy(z_l, xraylib.LA1_LINE)
                    except Exception:
                        continue
                    if abs(la1_e - energy) > tol:
                        continue  # La1 主线不在当前峰 -> 跳过（防 K 主峰被当 La1）
                    l_ok, _ = _l_line_fingerprint(z_l, peaks_by_e, lines, offset, tol)
                    if l_ok:
                        return l_cand, "L"
            return k_choice, "K"
        # 无 K 候选 -> 退 L（原逻辑，取最近，不要求指纹）
        return l_cands[0], "L"

    if k_choice is not None:
        return k_choice, "K"
    return None, None


def _nearest_peak_at(peaks_by_e: list[Peak], energy: float, tol: float) -> Optional[Peak]:
    nearby = [p for p in peaks_by_e if abs(p.center_kev - energy) <= tol]
    if not nearby:
        return None
    return min(nearby, key=lambda p: abs(p.center_kev - energy))


def _check_consistency(
    pk: Peak,
    z: int,
    series: str,
    peaks_by_e: list[Peak],
    tol: float,
    offset: float = 0.0,
) -> tuple[bool, str]:
    """检查同元素伴线是否在峰列表中且强度比合理（U#3 自洽）。

    伴线未检出时不直接判 False——弱元素/痕量元素伴线可能低于检出限，
    此时仅记 note，自洽性视为「未知」(True + note)，置信度由 snr 主导降级。
    只有伴线检出但比例严重偏离理论值，才判 False。
    """
    comp = _companion_line(z, series)
    if comp is None:
        return True, "无伴线公式"
    comp_name, comp_kev, ratio_theory = comp
    comp_kev_cal = comp_kev + offset  # 期望在原始能量轴上的位置
    nearby = [p for p in peaks_by_e if abs(p.center_kev - comp_kev_cal) <= tol * 1.8]
    if not nearby:
        # 弱元素伴线未达检出限，不判不自洽
        return True, f"{comp_name} 未检出(可能<LOD)"
    comp_pk = min(nearby, key=lambda p: abs(p.center_kev - comp_kev_cal))
    if pk.height <= 0 or comp_pk.height <= 0:
        return False, "强度非正"
    ratio_obs = comp_pk.height / pk.height  # companion / main
    # 理论 Kβ/Kα≈0.13–0.2，Lβ/Lα≈0.4–0.9；容差放宽到 ±80%（实测强度比本就粗）
    lo, hi = ratio_theory * 0.2, ratio_theory * 1.8
    ok = lo <= ratio_obs <= hi
    note = (
        f"{comp_name}/主线 观测={ratio_obs:.2f} 理论={ratio_theory:.2f}"
        + ("" if ok else "(比例偏离)")
    )
    return ok, note


def _strip_artifacts(peaks: list[Peak]) -> tuple[list[Peak], list[Peak]]:
    """U#3：剔假峰——和峰(pile-up)、逃逸峰(escape)。

    保守策略（宁可保留也不误剔真峰，误剔主元素的代价远高于多留一个假峰）：
    - escape: 仅当某小峰恰在强峰 E−1.74(±0.08) 且其高度 < 强峰 5% → 剔。
    - pile-up: 仅当某峰能量恰为两个强 K 线之和(±0.10) 且高度 < 两强峰均值 3% → 剔。
    靶材特征/散射峰不在此剔（留给归属阶段标 UNASSIGNED，报告单独说明）。
    """
    if len(peaks) < 3:
        return list(peaks), []

    sorted_peaks = sorted(peaks, key=lambda p: -p.height)
    strong = [p for p in sorted_peaks if p.snr >= 20][:6]  # 仅最强峰作参考
    strong_e = [p.center_kev for p in strong]
    strong_h = {p.center_kev: p.height for p in strong}

    artifacts: list[Peak] = []
    real: list[Peak] = []

    for pk in peaks:
        is_art = False
        h = pk.height
        # escape: E_main - 1.74
        for em in strong_e:
            if abs(pk.center_kev - (em - 1.74)) < 0.08 and pk.center_kev < em:
                if h < 0.05 * strong_h[em]:
                    pk.confidence = Confidence.ARTIFACT
                    is_art = True
                    break
        if is_art:
            artifacts.append(pk)
            continue
        # pile-up: E1 + E2
        for i, e1 in enumerate(strong_e):
            for e2 in strong_e[i:]:
                if abs(pk.center_kev - (e1 + e2)) < 0.10:
                    mean_h = 0.5 * (strong_h[e1] + strong_h[e2])
                    if h < 0.03 * mean_h:
                        pk.confidence = Confidence.ARTIFACT
                        is_art = True
                        break
            if is_art:
                break
        if is_art:
            artifacts.append(pk)
        else:
            real.append(pk)

    for p in real:
        p.confidence = Confidence.UNASSIGNED
    return real, artifacts


__all__ = [
    "assign_elements",
    "candidate_lines",
    "edge_energy",
    "ensure_lines_cache",
    "estimate_energy_offset",
    "fluorescent_yield",
    "line_energy",
    "line_probability",
    "load_lines_table",
    "nearest_line",
    "symbol_to_z",
    "z_to_symbol",
]
