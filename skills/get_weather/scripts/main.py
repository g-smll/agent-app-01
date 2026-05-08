"""
get_weather skill — 查询指定城市的实时天气信息
Usage: python main.py <城市名>
"""

import sys
import requests

# WMO 天气代码映射表
WEATHER_CODE_MAP = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Moderate showers", 82: "Violent showers",
    85: "Light snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


def get_weather(city: str) -> str:
    """获取指定城市的实时天气信息，包括温度、湿度、风速、天气状况等"""

    # Step 1: 城市名 → 经纬度
    geo_resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "zh"},
        timeout=10,
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()

    if not geo_data.get("results"):
        return f"Could not find location: {city}"

    location = geo_data["results"][0]
    lat = location["latitude"]
    lon = location["longitude"]
    tz = location.get("timezone", "auto")
    loc_name = location.get("name", city)
    country = location.get("country", "")

    # Step 2: 经纬度 → 天气
    weather_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "weather_code,wind_speed_10m,wind_direction_10m,precipitation",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "timezone": tz,
        },
        timeout=10,
    )
    weather_resp.raise_for_status()
    weather = weather_resp.json()["current"]

    weather_desc = WEATHER_CODE_MAP.get(weather["weather_code"], "Unknown")

    return (
        f"Location: {loc_name}, {country}\n"
        f"Weather: {weather_desc}\n"
        f"Temperature: {weather['temperature_2m']}°C (feels like {weather['apparent_temperature']}°C)\n"
        f"Humidity: {weather['relative_humidity_2m']}%\n"
        f"Wind: {weather['wind_speed_10m']} km/h (direction {weather['wind_direction_10m']}°)\n"
        f"Precipitation: {weather['precipitation']} mm"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <城市名>", file=sys.stderr)
        print("Example: python main.py 北京", file=sys.stderr)
        sys.exit(1)

    city_name = sys.argv[1]

    try:
        result = get_weather(city_name)
        print(result)
    except requests.exceptions.ConnectionError:
        print(f"Error: Network connection failed. Please check your internet.", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"Error: Request timed out. Please try again later.", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"Error: API request failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: Failed to get weather for {city_name}: {e}", file=sys.stderr)
        sys.exit(1)
