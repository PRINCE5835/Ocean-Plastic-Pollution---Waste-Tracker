import pandas as pd
import numpy as np

np.random.seed(42)

n = 60

countries = [
    "United States", "China", "India", "Indonesia", "Brazil",
    "Japan", "Germany", "United Kingdom", "France", "Canada",
    "Thailand", "Vietnam", "Philippines", "Egypt", "Nigeria",
    "Mexico", "Turkey", "South Korea", "Spain", "Australia",
    "Malaysia", "Pakistan", "Bangladesh", "Russia", "South Africa",
    "Argentina", "Colombia", "Italy", "Netherlands", "Chile",
    "Peru", "Kenya", "Ghana", "Morocco", "Algeria",
    "Saudi Arabia", "UAE", "Sri Lanka", "Nepal", "Myanmar",
    "Cambodia", "Ecuador", "Venezuela", "Portugal", "Sweden",
    "Norway", "Denmark", "Finland", "New Zealand", "Ireland",
    "Greece", "Poland", "Ukraine", "Romania", "Tanzania",
    "Mozambique", "Senegal", "Angola", "Croatia", "Slovenia"
]

data = {
    "country": countries[:n],
    "coastal_population": np.random.randint(1_000_000, 50_000_000, n),
    "gdp_per_capita": np.random.randint(500, 70000, n),
    "mismanaged_waste_rate": np.round(np.random.uniform(0.05, 0.85, n), 2),
    "plastic_waste_kg_per_day": np.round(np.random.uniform(0.01, 0.50, n), 3),
    "recycled_rate": np.round(np.random.uniform(0.02, 0.60, n), 2),
}

df = pd.DataFrame(data)

df["high_risk"] = (
    ((df["mismanaged_waste_rate"] > 0.40) & (df["coastal_population"] > 10_000_000)) |
    ((df["mismanaged_waste_rate"] > 0.60) & (df["gdp_per_capita"] < 15000))
).astype(int)

csv_path = "dataset/plastic_waste_data.csv"
df.to_csv(csv_path, index=False)
print(f"Dataset saved to {csv_path}")
print(df.head())
print("\nClass distribution:\n", df["high_risk"].value_counts())
