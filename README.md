# Ocean Plastic Pollution & Waste Tracker

A beginner full-stack machine learning project that classifies regional pollution risk levels and visualizes plastic waste trends. Built with a Python ML model, FastAPI backend, and a plain HTML/JS frontend with Chart.js.

---

## Project Structure

```
.
├── dataset/
│   ├── generate_dataset.py      # Script to create synthetic plastic waste dataset
│   └── plastic_waste_data.csv   # Generated dataset (60 sample rows)
├── model/
│   ├── train_model.py           # Trains a DecisionTreeClassifier and saves it
│   ├── plastic_risk_model.pkl   # Saved trained model
│   └── feature_importance.png   # Feature importance bar chart
├── backend/
│   └── app.py                   # FastAPI server with /predict and /trends endpoints
├── frontend/
│   └── index.html               # HTML/CSS/JS UI with Chart.js bar chart
└── README.md                    # This file
```

---

## Dataset

### Source

This project uses a **synthetically generated dataset** modeled after real-world Kaggle datasets such as:

- [Global Plastic Waste 2023](https://www.kaggle.com/datasets/annabzh/global-plastic-waste-2023)
- [Plastic Pollution](https://www.kaggle.com/datasets/vichisingh/plastic-pollution)

Our synthetic dataset (`dataset/plastic_waste_data.csv`) contains **60 records** with the following features:

| Feature                   | Description                                      |
|---------------------------|--------------------------------------------------|
| `country`                 | Name of the country/region                       |
| `coastal_population`      | Population living within 50 km of the coast      |
| `gdp_per_capita`          | Gross Domestic Product per person (USD)          |
| `mismanaged_waste_rate`   | Proportion of waste that is mismanaged (0 – 1)   |
| `plastic_waste_kg_per_day`| Plastic waste generated per person per day (kg)  |
| `recycled_rate`           | Proportion of waste that is recycled (0 – 1)     |
| `high_risk`               | **Target:** 1 = High Risk, 0 = Low Risk          |

The label (`high_risk`) is derived using simple heuristics:

- `high_risk = 1` if mismanaged waste rate > 0.40 **and** coastal population > 10M, **or** if mismanaged waste rate > 0.60 **and** GDP per capita < 15,000.
- Otherwise `high_risk = 0`.

---

## ML Model Training

### Algorithm

A **Decision Tree Classifier** (`sklearn.tree.DecisionTreeClassifier`) with a maximum depth of 4 to prevent overfitting.

### Training Script

Run `model/train_model.py`:

```bash
python model/train_model.py
```

What the script does:

1. Loads the CSV dataset from `dataset/plastic_waste_data.csv`.
2. Selects the four input features: `coastal_population`, `gdp_per_capita`, `mismanaged_waste_rate`, `plastic_waste_kg_per_day`.
3. Splits data 80/20 into training and test sets (`train_test_split`, `random_state=42`).
4. Trains a `DecisionTreeClassifier` on the training set.
5. Evaluates accuracy and prints a classification report.
6. Plots and saves feature importance to `model/feature_importance.png`.
7. Saves the trained model to `model/plastic_risk_model.pkl` using `joblib`.

### Sample Results

Typical test accuracy on the synthetic dataset is between **0.90 and 1.00** (the dataset is simple by design for demonstration purposes). Feature importance varies but `mismanaged_waste_rate` and `coastal_population` tend to dominate.

---

## Backend API (FastAPI)

### Setup

```bash
pip install fastapi uvicorn joblib scikit-learn pandas pydantic
```

### Run the Server

```bash
uvicorn backend.app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Endpoints

#### `POST /predict`

Accepts JSON with four fields and returns the ML risk classification.

**Request body:**

```json
{
  "coastal_population": 12000000,
  "gdp_per_capita": 8000,
  "mismanaged_waste_rate": 0.55,
  "plastic_waste_kg_per_day": 0.15
}
```

**Response:**

```json
{
  "risk": "High Risk",
  "confidence": 0.917,
  "input": { ... }
}
```

#### `GET /trends`

Returns synthetic yearly trend data for recycled vs mismanaged waste (million tonnes) from 2018–2024. Used to power the frontend chart.

---

## Frontend (HTML + Chart.js)

Open `frontend/index.html` directly in a browser (no build step required).

### Features

- **Form** to enter coastal population, GDP per capita, mismanaged waste rate, and plastic waste per day.
- **Risk badge** (red "High Risk" or green "Low Risk") plus confidence percentage after calling `POST /predict`.
- **Multi-bar chart** built with **Chart.js** (loaded from CDN) showing **Recycled Waste** vs **Mismanaged Waste** over recent years (data from `GET /trends`).

No JavaScript frameworks or wrapper libraries — just plain `fetch` calls and a direct `new Chart()` instantiation.

---

## How to Run (Full Stack — Local)

```bash
# Step 1: Generate the dataset
python dataset/generate_dataset.py

# Step 2: Train the model
python model/train_model.py

# Step 3: Install dependencies
pip install -r requirements.txt

# Step 4: Start the backend
uvicorn backend.app:app --reload

# Step 5: Open the frontend
# Open frontend/index.html directly in your browser (file:// or http://127.0.0.1:5500)
# API calls go to http://127.0.0.1:8000
```

---

## Deploy: Backend on Render + Frontend on Netlify

The backend (FastAPI API) deploys on **Render**. The frontend (static HTML/JS) deploys on **Netlify**.
A `netlify.toml` file proxies API calls from Netlify to Render so there are no CORS issues.

---

### Step 1 — Deploy Backend to Render

1. Push this repo to GitHub.
2. Go to **https://dashboard.render.com** → **New +** → **Web Service**.
3. Connect your GitHub repo and enter:

   | Field | Value |
   |---|---|
   | **Name** | `ocean-plastic-tracker-api` |
   | **Runtime** | `Python` |
   | **Build Command** | `pip install -r requirements.txt` |
   | **Start Command** | `uvicorn backend.app:app --host 0.0.0.0 --port $PORT` |
   | **Plan** | **Free** |

4. Click **Create Web Service** and wait ~3 minutes.
5. Copy your Render URL, e.g. `https://ocean-plastic-tracker-api.onrender.com`.

---

### Step 2 — Update netlify.toml with Your Render URL

Edit `netlify.toml` and replace `YOUR_RENDER_URL` with your actual Render URL:

```toml
[[redirects]]
  from = "/predict"
  to = "https://ocean-plastic-tracker-api.onrender.com/predict"
  status = 200
  force = true

[[redirects]]
  from = "/trends"
  to = "https://ocean-plastic-tracker-api.onrender.com/trends"
  status = 200
  force = true
```

Then commit and push the change:

```bash
git add netlify.toml
git commit -m "Set Render backend URL"
git push
```

---

### Step 3 — Deploy Frontend to Netlify

1. Go to **https://app.netlify.com** → **Add new site** → **Import an existing project**.
2. Connect your GitHub repo and select it.
3. Leave **Build command** empty and **Publish directory** as `frontend/`.
4. Click **Deploy site**.

After ~1 minute, Netlify gives you a URL like `https://ocean-plastic-tracker.netlify.app` — open it in your browser.

The frontend calls `/predict` and `/trends` via relative paths. Netlify proxies these requests to your Render backend automatically.

---

### How It Works (Request Flow)

```
Browser → netlify.app/               → serves frontend/index.html
Browser → netlify.app/predict        → netlify.toml proxies → render.com/predict
Browser → netlify.app/trends         → netlify.toml proxies → render.com/trends
```

---

## Dependencies

- Python 3.9+
- scikit-learn
- pandas
- numpy
- joblib
- FastAPI
- uvicorn
- pydantic
- matplotlib (for feature importance plot)
- Chart.js (loaded via CDN in the frontend)

---

## Notes

- This project is designed for **educational / demonstration purposes**. The dataset is synthetic and the model is trained on simple heuristic labels.
- For production use, replace the synthetic dataset with real-world data from sources like [Our World in Data](https://ourworldindata.org/plastic-pollution) or Kaggle.
- Locally: frontend uses `API_BASE = ""` → calls go to `localhost:8000`. On Netlify: same empty `API_BASE` but Netlify proxies `/predict` and `/trends` to Render.

---

*Built as a beginner full-stack ML project for learning purposes.*
