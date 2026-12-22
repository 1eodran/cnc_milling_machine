"""공구 주문 탭의 공구 아이콘과 30일 재고 그래프"""

from base64 import b64encode

_STEEL, _LINE, _EMPTY = "#aab3be", "#7b8794", "#d63a34"
CHART_DAYS = 30

_BODY = f'fill="{_STEEL}" stroke="#4d5763" stroke-width="1.2" stroke-linejoin="round"'
_FLUTE = 'fill="none" stroke="#4d5763" stroke-width="1.3"'
_ICONS = {
    # 끝이 평평한 날
    "엔드밀": f'<path d="M9 2h6v9H9zM8 11h8v11H8z" {_BODY}/><path d="M8 16l8-4M8 20.5l8-4.5M11 22l5-2.6" {_FLUTE}/>',
    # 끝이 뾰족한 날
    "드릴": f'<path d="M9.5 1h5v7h-5zM9 8h6v11l-3 4-3-4z" {_BODY}/><path d="M9 13l6-4M9 17l6-4M9.6 20l5.4-3.6" {_FLUTE}/>',
    # 홀더에 끼워 쓰는 마름모꼴 날
    "인서트": f'<path d="M12 2.5l8 9.5-8 9.5L4 12z" {_BODY}/><circle cx="12" cy="12" r="2.8" fill="#4d5763"/>',
}


def _img(svg: str, alt: str) -> str:
    return f'<img src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}" alt="{alt}">'


def tool_icon_html(tool_name: str) -> str:
    shape = next((s for name, s in _ICONS.items() if tool_name.startswith(name)), "")
    return _img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24">{shape}</svg>', "")


def stock_chart_html(stock: float, usage: float, order_qty: int, arrival_day: int, alt: str) -> str:
    """오늘부터 30일 동안의 재고. 재고가 0인 기간은 빨간 선으로 표시한다."""
    empty_day = stock / usage
    points = [(0, stock)]
    if empty_day < min(arrival_day, CHART_DAYS):
        points.append((empty_day, 0))
    if arrival_day <= CHART_DAYS:
        left = max(stock - usage * arrival_day, 0)
        points += [(arrival_day, left), (arrival_day, left + order_qty)]
        stock, start = left + order_qty, arrival_day
    else:
        start = 0
    if start + stock / usage < CHART_DAYS:
        points.append((start + stock / usage, 0))
    points.append((CHART_DAYS, max(stock - usage * (CHART_DAYS - start), 0)))

    top = max(y for _, y in points)
    xy = [(x * 10, 46 - y / top * 42) for x, y in points]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    empty = "".join(
        f'<path d="M{x1:.1f} 46H{x2:.1f}" stroke="{_EMPTY}" stroke-width="4" vector-effect="non-scaling-stroke"/>'
        for (x1, _), (x2, _), (_, a), (_, b) in zip(xy, xy[1:], points, points[1:]) if a == b == 0
    )
    return _img(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 48" preserveAspectRatio="none">'
        f'<path d="M0 46H300" stroke="{_LINE}" stroke-opacity=".5" vector-effect="non-scaling-stroke"/>'
        f'<polygon points="0,46 {line} 300,46" fill="{_LINE}" fill-opacity=".22"/>'
        f'<polyline points="{line}" fill="none" stroke="{_LINE}" stroke-width="2" vector-effect="non-scaling-stroke"/>'
        f'{empty}</svg>', alt)
