import requests

import os
from dotenv import load_dotenv

load_dotenv()

def get_route_distance(
    origin: str,
    destination: str,
    waypoints: list[str] = None,
    api_key: str = "",
    mode: str = "driving"
) -> dict:
    """
    预估起点到终点（含途经点）的总距离和时间
    
    :param origin: 起点，支持地址字符串或 "lat,lng" 坐标
    :param destination: 终点
    :param waypoints: 途经点列表，最多25个
    :param api_key: Google Maps API Key
    :param mode: 出行方式 driving / walking / bicycling / transit
    :return: 包含总距离、总时间、分段信息的字典
    """
    url = "https://maps.googleapis.com/maps/api/directions/json"

    params = {
        "origin": origin,
        "destination": destination,
        "mode": mode,
        "key": api_key,
        "language": "zh-CN",
    }

    # 添加途经点
    if waypoints:
        params["waypoints"] = "|".join(waypoints)

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    if data["status"] != "OK":
        raise ValueError(f"API 请求失败: {data['status']} - {data.get('error_message', '')}")

    route = data["routes"][0]
    legs = route["legs"]

    # 累加所有 leg 的距离和时间
    total_distance_m = sum(leg["distance"]["value"] for leg in legs)
    total_duration_s = sum(leg["duration"]["value"] for leg in legs)

    # 分段信息
    segments = []
    for i, leg in enumerate(legs):
        segments.append({
            "segment": i + 1,
            "from": leg["start_address"],
            "to": leg["end_address"],
            "distance_km": round(leg["distance"]["value"] / 1000, 2),
            "duration_min": round(leg["duration"]["value"] / 60, 1),
        })

    return {
        "total_distance_km": round(total_distance_m / 1000, 2),
        "total_duration_min": round(total_duration_s / 60, 1),
        "segments": segments,
    }


if __name__ == "__main__":
    API_KEY = os.getenv('MAP_API_KEY')

    result = get_route_distance(
        origin="Tiananmen Square, Beijing",
        destination="The Bund, Shanghai",
        waypoints= ["Quancheng Square, Jinan", "Confucius Temple, Nanjing", "Suzhou Garden, Suzhou"],
        api_key=API_KEY,
    )

    print(f"总距离：{result['total_distance_km']} km")
    print(f"预计用时：{result['total_duration_min']} 分钟")
    print("\n分段详情：")
    for seg in result["segments"]:
        print(f"  第{seg['segment']}段 {seg['from']} → {seg['to']}")
        print(f"    距离: {seg['distance_km']} km，用时: {seg['duration_min']} 分钟")