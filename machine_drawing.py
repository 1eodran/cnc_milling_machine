"""CNC 밀링 머신(머시닝센터) 옆모습 그림. 확인할 부품만 위험 등급 색으로 칠한다."""

from base64 import b64encode

RISK_COLORS = {"caution": "#c99700", "warning": "#e0701a", "critical": "#d63a34", "normal": "#2f9e62"}
_STEEL = "#aab3be"

# 이름표 위치 (왼쪽 %, 세로 가운데 %)와 하는 일
PARTS = {
    "모터": (0, 13.3, "주축을 돌리는 힘을 냅니다"),
    "스핀들": (0, 49.2, "공구를 잡고 빠르게 도는 주축입니다"),
    "공구": (0, 66.4, "재료를 직접 깎는 날입니다"),
    "테이블": (0, 80.9, "재료를 고정하고 움직입니다"),
    "냉각계통": (82, 43, "절삭유를 뿌려 열을 식힙니다"),
}

# 고장 원인과 생기는 때, 관련 부품. 화면과 AI가 함께 쓴다
CAUSES = {
    "twf": ("공구 마모", "공구를 약 200분 넘게 썼을 때"),
    "hdf": ("방열 불량", "온도 차이가 작고 회전이 느릴 때"),
    "pwf": ("출력 이상", "출력이 3,500~9,000W를 벗어날 때"),
    "osf": ("과부하", "많이 닳은 공구에 큰 토크가 걸릴 때"),
}
FAIL_PARTS = {
    "TWF": ["스핀들", "공구"],
    "HDF": ["냉각계통"],
    "PWF": ["모터"],
    "OSF": ["스핀들", "테이블"],
}


def _svg(risky: set, risk: str) -> str:
    c = {name: RISK_COLORS[risk] if name in risky else _STEEL for name in PARTS}
    fins = "".join(f'<path d="M165 {y}h46" stroke="#000" stroke-opacity=".28" stroke-width="2"/>'
                   for y in range(22, 58, 6))
    flutes = "".join(f'<path d="M182 {y}l12 -6" stroke="#000" stroke-opacity=".4" stroke-width="1.6"/>'
                     for y in range(163, 185, 6))
    slots = "".join(f'<path d="M{x} 206h10v4h-10z" fill="#000" fill-opacity=".35"/>'
                    for x in (122, 150, 178, 206, 234))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 370 256">
<defs>
  <linearGradient id="round" x1="0" x2="1"><stop offset="0" stop-color="#000" stop-opacity=".3"/><stop offset=".35" stop-color="#fff" stop-opacity=".45"/><stop offset="1" stop-color="#000" stop-opacity=".35"/></linearGradient>
  <linearGradient id="body" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#d5dbe2"/><stop offset="1" stop-color="#97a1ad"/></linearGradient>
</defs>
<g stroke="#4d5763" stroke-width="1.4" stroke-linejoin="round">
  <path d="M84 218h226l8 28H76z" fill="url(#body)"/>
  <path d="M84 226h228" stroke-opacity=".35"/>
  <path d="M250 24h48q6 0 6 6v188h-60V30q0-6 6-6z" fill="url(#body)"/>
  <path d="M252 70v140M260 70v140" stroke-opacity=".4"/>
  <path d="M146 64h104v50H158q-12 0-12-12z" fill="url(#body)"/>
  <path d="M222 74h18v30h-18z" fill="#66717d" stroke-opacity=".5"/>
</g>
<g stroke="#4d5763" stroke-width="1.4" stroke-linejoin="round">
  <path d="M174 8h28v8h-28z" fill="{c['모터']}"/>
  <path d="M164 16h48v48h-48z" fill="{c['모터']}"/><path d="M164 16h48v48h-48z" fill="url(#round)" stroke="none"/>{fins}
  <path d="M166 114h44v20l-6 14h-32l-6-14z" fill="{c['스핀들']}"/><path d="M166 114h44v20l-6 14h-32l-6-14z" fill="url(#round)" stroke="none"/>
  <path d="M166 126h44" stroke-opacity=".5"/>
  <path d="M176 148h24l-3 9h-18z" fill="{c['공구']}"/><path d="M182 157h12v29h-12z" fill="{c['공구']}"/>
  <path d="M176 148h24l-3 9h-18z" fill="url(#round)" stroke="none"/>{flutes}
  <path d="M140 184h41v6h14v-6h33v18h-88z" fill="#e0c9a0"/>
  <path d="M130 188h10v14h-10zM228 188h10v14h-10z" fill="#66717d"/>
  <path d="M106 202h152v10H106z" fill="{c['테이블']}"/>{slots}
  <path d="M136 212h92v6h-92z" fill="{c['테이블']}"/>
</g>
<path d="M334 158C334 122 292 132 256 134 226 136 222 142 214 156" fill="none" stroke="#4d5763" stroke-width="7" stroke-linecap="round"/>
<path d="M334 158C334 122 292 132 256 134 226 136 222 142 214 156" fill="none" stroke="{c['냉각계통']}" stroke-width="4.5" stroke-linecap="round"/>
<path d="M211 161l-9 17M215 163l-8 17M207 160l-8 14" stroke="#4aa3df" stroke-width="1.8" stroke-linecap="round" stroke-dasharray="4 3"/>
<g stroke="#4d5763" stroke-width="1.4"><path d="M322 150h24v12h-24z" fill="{c['냉각계통']}"/>
  <rect x="312" y="162" width="46" height="60" rx="4" fill="{c['냉각계통']}"/><rect x="312" y="162" width="46" height="60" rx="4" fill="url(#round)" stroke="none"/>
  <path d="M320 186h30v26h-30z" fill="#4aa3df" fill-opacity=".75"/></g>
<g stroke="#87919c" stroke-width="1.2" fill="#87919c"><path d="M52 34H164M52 126H166M52 170H181M52 207H106"/>
  <circle cx="164" cy="34" r="2.4"/><circle cx="166" cy="126" r="2.4"/><circle cx="181" cy="170" r="2.4"/><circle cx="106" cy="207" r="2.4"/></g>
</svg>'''


def machine_html(risky: set, risk: str) -> str:
    image = b64encode(_svg(risky, risk).encode()).decode()
    alt = f"확인할 부품: {', '.join(p for p in PARTS if p in risky)}" if risky else "확인할 부품 없음"
    labels = "".join(
        f'<span class="{"on" if name in risky else ""}" style="left:{x}%;top:{y}%" tabindex="0">{name}<em>{role}</em></span>'
        for name, (x, y, role) in PARTS.items()
    )
    return (f'<div class="machine"><img src="data:image/svg+xml;base64,{image}" alt="{alt}">{labels}</div>')
