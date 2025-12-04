# weather_utils.py
import requests
import pandas as pd
import time

def fetch_weather_data(dates, lat=10.7769, lon=106.7009, api_key="YOUR_API_KEY"):
    """Gọi API OpenWeather để lấy dữ liệu thời tiết theo danh sách ngày"""
    weather_data = []
    for d in pd.to_datetime(dates).dropna().unique():
        ts = int(time.mktime(d.timetuple()))
        url = "https://api.openweathermap.org/data/2.5/onecall/timemachine"
        params = {"lat": lat, "lon": lon, "dt": ts, "appid": api_key, "units": "metric"}
        try:
            res = requests.get(url, params=params)
            res.raise_for_status()
            data = res.json()
            if "current" in data:
                weather_data.append({
                    "date": pd.to_datetime(d.date()),
                    "temp": data["current"].get("temp"),
                    "humidity": data["current"].get("humidity"),
                    "wind_speed": data["current"].get("wind_speed"),
                    "pressure": data["current"].get("pressure"),
                    "weather_main": data["current"]["weather"][0]["main"]
                })
            time.sleep(1)  # tránh giới hạn gọi API
        except Exception as e:
            print(f"Lỗi khi lấy thời tiết cho {d}: {e}")
    return pd.DataFrame(weather_data)

def merge_weather_with_train(train_path="train_clean.csv", output_path="train_weather_clean.csv", api_key="YOUR_API_KEY"):
    """Ghép dữ liệu thời tiết vào train_clean.csv"""
    df_train = pd.read_csv(train_path)
    if "date" not in df_train.columns:
        raise ValueError("File train_clean.csv không có cột 'date'!")

    df_train["date"] = pd.to_datetime(df_train["date"])
    weather_df = fetch_weather_data(df_train["date"], api_key=api_key)
    df_merge = pd.merge(df_train, weather_df, on="date", how="left")

    df_merge.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✅ Đã lưu dữ liệu có thời tiết: {output_path}")
    return df_merge
