"""Build the visible formula from the same frozen equation and evaluated constants as the fit."""
import re
from html import escape

PR_NAMES = ("alpha_linear", "alpha_quadratic", "log_b_ratio")
PR_MEANINGS = ("改变 ln(A/A_Soave) 对 x 的一次项", "改变 ln(A/A_Soave) 对 x 的二次项",
               "ln(b/b_PR)，决定有效共体积的倍率")


def formulae(spec, fit):
    eq = spec.get("equation", {})
    resolved = fit.get("resolved_equation", {})
    constants = resolved.get("constants", {})
    params = fit["parameters"]
    if spec["model"] == "standard_PR":
        return "标准 Peng–Robinson 方程", ["p = RTρ/(1 − bρ) − A(T)ρ²/(1 + 2bρ − b²ρ²)"]
    if spec["model"] != "user_expression":
        lines = ["p = RTρ/(1 − bρ) − A(T)ρ²/(1 + 2bρ − b²ρ²)",
                 "x = 1 − T/Tc，A(T) = a_c [1 + κ(1 − √(T/Tc))]² exp(c₁x + c₂x²)",
                 "a_c = 0.457235529 R²Tc²/Pc，b = 0.077796074 RTc/Pc · exp(c₃)",
                 "κ = 0.37464 + 1.54226ω − 0.26992ω²"]
        if constants and all(name in params for name in PR_NAMES):
            lines.extend([f"x = 1 − T/({constants['Tc']:.10g} K)，b = {constants['b']:.10g} m³/mol",
                          f"A(T) / (Pa·m⁶/mol²) = {constants['a_c']:.10g} [1 + ({constants['κ']:.10g})(1 − √(T/Tc))]² exp(({params[PR_NAMES[0]]:.10g})x + ({params[PR_NAMES[1]]:.10g})x²)"])
        return "修正 Peng–Robinson 方程", lines
    if not eq:
        return "自定义方程", ["此历史运行未冻结方程正文。"]
    fields = [("p", "expression"), ("αʳ", "residual_expression")] if eq["kind"] == "pvt" else [("αʳ", "alpha_r"), ("α⁰", "alpha_0")]
    lines = []
    for lhs, key in fields:
        if eq.get(key):
            expr = eq[key]
            lines.append(f"{lhs} = {expr}")
            if constants:
                numeric = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: f"({constants[m[0]]:.10g})" if m[0] in constants else m[0], expr)
                lines.append(f"{lhs} = {numeric}")
    if eq.get("closure") == "integrate_ideal_limit":
        lines.append("αʳ(T,ρ) = ∫₀^ρ [p(T,s)/(sRT) − 1] ds/s")
    if eq.get("virial_b2_expression"):
        lines.append(f"B₂ / (m³/mol) = {eq['virial_b2_expression']}")
    for k, expr in eq.get("parameter_expressions", {}).items():
        lines.append(f"{k} = {expr}")
    if resolved.get("reducing"):
        red = resolved["reducing"]
        lines.append(f"τ = ({red['T_red']:.10g} K)/T，δ = ρ/({red['rho_red']:.10g} mol/m³)")
    return eq["id"], lines


def equation_sections(result):
    spec = result["protocol"]
    sections = []
    for i, (fluid, fit) in enumerate(result["fits"].items()):
        title, lines = formulae(spec, fit)
        rows = []
        for k, v in fit["parameters"].items():
            j = list(PR_NAMES if spec["model"] != "user_expression" else spec.get("parameter_names", fit["parameters"])).index(k)
            pr = spec["model"] != "user_expression"
            unit = "1" if pr else spec.get("equation", {}).get("parameter_units", {}).get(k, "未登记")
            desc = PR_MEANINGS[j] if pr else spec.get("equation", {}).get("parameter_meanings", {}).get(k, "")
            display = f"c{'₁₂₃'[j]} ({k})" if pr else k
            bound = fit.get("active_bounds", [0]*len(fit["parameters"]))[j]
            nums = [spec[field][j] for field in ("lower", "initial", "upper")]
            cells = [display, unit, *(f"{n:.8g}" for n in nums), f"{v:.10g}", {-1:"下限", 0:"—", 1:"上限"}[bound], desc]
            rows.append("<tr>"+"".join("<td>"+escape(str(c))+"</td>" for c in cells)+"</tr>")
        diagnostics = ""
        if "local_rank" in fit:
            scope = "全部流体共用训练集" if spec["mode"] == "shared" else "本流体训练集"
            diagnostics = (f"{scope} · 有效局部秩 {fit['local_rank']}/{fit['parameter_count']}（按参数上下界跨度缩放，阈值 10⁻⁶）"
                           f" · 训练预测失败 {fit['train_failures']} · 起点 {len(fit['trials'])} 个 · "
                           f"{'优化器已收敛' if fit['success'] else '优化器未收敛'}")
        if fit.get("estimate_status") not in (None, "estimated", "fixed"):
            diagnostics += " · " + escape(fit["estimate_status"])
        text = "".join("<div>"+escape(line)+"</div>" for line in lines)
        sections.append(f'<article data-equation="{escape(fluid, quote=True)}"'+(" hidden" if i else "")+
                        f'><h3>{escape(fluid)} · {escape(title)}</h3><div class="formula">{text}</div>'
                        '<p>SI 摩尔制 · T / K，ρ / (mol/m³)，v / (m³/mol)，p / Pa，αʳ、τ、δ / 1。代入式数值经舍入。</p>'
                        '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{s}</th>' for s in
                        ("参数", "单位", "下限", "初值", "上限", "拟合值", "触界", "模型内含义"))+
                        '</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div><p>'+diagnostics+'</p></article>')
    return ''.join(sections)
