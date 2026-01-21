# TidalSeismic AI - Quick Start Guide

## Step-by-Step Instructions

### OPTION 1: Run Locally (Recommended for First Time)

**Step 1: Open Terminal**
- Mac: Press Cmd + Space, type "Terminal", press Enter
- Windows: Press Win + R, type "cmd", press Enter
- Linux: Press Ctrl + Alt + T

**Step 2: Navigate to the folder**
```bash
cd ~/Downloads/tidal_seismic_app
```
(Adjust path based on where you saved the files)

**Step 3: Create virtual environment**
```bash
# Mac/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**Step 4: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 5: Run the app**
```bash
streamlit run app.py
```

**Step 6: Open browser**
Go to: http://localhost:8501

**Step 7: To stop**
Press Ctrl+C in terminal

---

### OPTION 2: Run with Docker

**Step 1: Install Docker**
Download from https://www.docker.com/products/docker-desktop

**Step 2: Open terminal and navigate to folder**
```bash
cd ~/Downloads/tidal_seismic_app
```

**Step 3: Run with one command**
```bash
docker-compose up --build
```

**Step 4: Open browser**
Go to: http://localhost:8501

**Step 5: To stop**
Press Ctrl+C or run: `docker-compose down`

---

### OPTION 3: Deploy to Streamlit Cloud (Free Public URL)

**Step 1: Create GitHub account**
Go to https://github.com and sign up

**Step 2: Create new repository**
- Click "New repository"
- Name it: tidal-seismic-ai
- Make it Public
- Click "Create repository"

**Step 3: Upload files via GitHub web interface**
- Click "uploading an existing file"
- Drag all files from tidal_seismic_app folder
- Click "Commit changes"

**Step 4: Deploy on Streamlit Cloud**
- Go to https://share.streamlit.io
- Click "Sign in with GitHub"
- Click "New app"
- Select your repository: tidal-seismic-ai
- Main file path: app.py
- Click "Deploy"

**Step 5: Wait 2-5 minutes**
Your app will be live at: https://YOUR-USERNAME-tidal-seismic-ai.streamlit.app

---

## Using the Application

### Page 1: Home
- Overview of the project
- Quick demo comparing random vs. tidal-clustered earthquakes

### Page 2: Data Sources
- Fetch real earthquake data from:
  - USGS (Americas)
  - EMSC (Europe)
  - GeoNet (New Zealand)
  - IRIS (Global)
  - JMA (Japan)
- Fetch tidal data from NOAA

### Page 3: Analysis
- Configure magnitude and depth filters
- Run Chi-square statistical test
- View visualizations

### Page 4: ML Prediction
- Train LSTM model (simulated)
- View model performance metrics
- See feature importance

### Page 5: Results
- View comprehensive dashboard
- Export data as CSV
- Export results as JSON

### Page 6: Documentation
- Theory behind tidal-seismic correlations
- Data source details
- Methodology explanation
- API reference

---

## Troubleshooting

**"Command not found: python"**
Try `python3` instead of `python`

**"Port 8501 already in use"**
Run on different port: `streamlit run app.py --server.port 8502`

**"ModuleNotFoundError"**
Make sure you activated the virtual environment and ran `pip install -r requirements.txt`

**Network errors when fetching data**
Check your internet connection. Some corporate networks block API calls.

---

## File Structure

```
tidal_seismic_app/
├── app.py              <- Main application (run this)
├── ml_module.py        <- Machine learning code
├── requirements.txt    <- Python dependencies
├── Dockerfile          <- Docker configuration
├── docker-compose.yml  <- Docker orchestration
├── README.md           <- Full documentation
├── DEPLOYMENT_GUIDE.md <- Detailed deployment steps
├── QUICKSTART.md       <- This file
├── .gitignore          <- Git ignore rules
├── .streamlit/
│   └── config.toml     <- Streamlit settings
└── data/
    └── sample_earthquakes.csv <- Sample data
```

---

## Need Help?

1. Check the DEPLOYMENT_GUIDE.md for detailed instructions
2. Check the README.md for project documentation
3. Open an issue on GitHub if you find bugs
