import requests

API_KEY = "c6004fa67cms597414a4a22109350116557jsn2803bee0c172"

url = "https://therundown-therundown-v1.p.rapidapi.com/sports/4/events/today"
headers = {
    "X-RapidAPI-Key": API_KEY,
    "X-RapidAPI-Host": "therundown-therundown-v1.p.rapidapi.com"
}

response = requests.get(url, headers=headers)
print("Status:", response.status_code)
print("Response:", response.json())