# 🚀 TidalSeismic AI - Complete Deployment Guide

This guide covers **three ways** to run TidalSeismic AI:
1. **Local Python** - Quickest for development
2. **Docker** - Best for consistent environments
3. **Streamlit Cloud** - Free public hosting

---

## 📋 Prerequisites

Before starting, make sure you have:

| Tool | Version | Check Command |
|------|---------|---------------|
| Python | 3.9+ | `python --version` |
| pip | Latest | `pip --version` |
| Git | Any | `git --version` |
| Docker (optional) | 20+ | `docker --version` |

---

## 🖥️ Option 1: Local Python Installation

### Step 1: Download the Project

**Option A: Clone from GitHub (if uploaded)**
```bash
git clone https://github.com/YOUR_USERNAME/tidal-seismic-ai.git
cd tidal-seismic-ai
```

**Option B: Copy files manually**
Create a folder and copy all the downloaded files into it:
```
tidal_seismic_app/
├── app.py
├── ml_module.py
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yml
└── .streamlit/
    ├── config.toml
    └── secrets.toml.template
```

### Step 2: Create Virtual Environment (Recommended)

**macOS/Linux:**
```bash
cd tidal_seismic_app
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
cd tidal_seismic_app
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:
- `streamlit` - Web interface
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `plotly` - Interactive visualizations
- `scipy` - Statistical analysis
- `scikit-learn` - Machine learning utilities

**Optional: Install TensorFlow for full ML capabilities**
```bash
pip install tensorflow>=2.13.0
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Access the App

Open your browser and go to:
```
http://localhost:8501
```

You should see the TidalSeismic AI interface! 🎉

### Stopping the App

Press `Ctrl+C` in the terminal to stop the server.

---

## 🐳 Option 2: Docker Deployment

Docker provides a consistent environment that works on any system.

### Step 1: Install Docker

**macOS:**
```bash
# Install Docker Desktop from https://www.docker.com/products/docker-desktop
# Or use Homebrew:
brew install --cask docker
```

**Windows:**
Download Docker Desktop from https://www.docker.com/products/docker-desktop

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install docker.io docker-compose
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER
# Log out and back in for group changes to take effect
```

### Step 2: Navigate to Project Directory

```bash
cd tidal_seismic_app
```

### Step 3: Build and Run with Docker Compose (Easiest)

```bash
docker-compose up --build
```

This will:
1. Build the Docker image
2. Start the container
3. Expose the app on port 8501

### Step 4: Access the App

Open your browser:
```
http://localhost:8501
```

### Running in Background (Detached Mode)

```bash
docker-compose up -d --build
```

### Stopping the Container

```bash
docker-compose down
```

### Alternative: Build and Run Manually

```bash
# Build the image
docker build -t tidal-seismic-ai .

# Run the container
docker run -p 8501:8501 tidal-seismic-ai
```

### Viewing Logs

```bash
docker-compose logs -f
```

---

## ☁️ Option 3: Streamlit Cloud Deployment (Free Hosting)

Deploy your app publicly for free on Streamlit Cloud.

### Step 1: Create GitHub Repository

1. Go to https://github.com/new
2. Create a new repository named `tidal-seismic-ai`
3. Make it **Public** (required for free Streamlit Cloud)

### Step 2: Push Code to GitHub

```bash
cd tidal_seismic_app

# Initialize git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: TidalSeismic AI application"

# Add remote (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/tidal-seismic-ai.git

# Push
git branch -M main
git push -u origin main
```

### Step 3: Sign Up for Streamlit Cloud

1. Go to https://share.streamlit.io/
2. Click "Sign up" or "Continue with GitHub"
3. Authorize Streamlit to access your GitHub

### Step 4: Deploy the App

1. Click **"New app"** button
2. Fill in the details:
   - **Repository:** `YOUR_USERNAME/tidal-seismic-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **"Deploy!"**

### Step 5: Wait for Deployment

Deployment takes 2-5 minutes. You'll see logs showing:
- Dependency installation
- App startup

### Step 6: Access Your Public App

Your app will be available at:
```
https://YOUR_USERNAME-tidal-seismic-ai.streamlit.app
```

### Updating the App

Any push to your GitHub `main` branch automatically redeploys:

```bash
# Make changes to app.py
git add .
git commit -m "Update: Added new feature"
git push
```

---

## 🔧 Configuration Options

### Environment Variables

Create a `.env` file for local configuration:

```bash
# .env
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
```

### Secrets (API Keys, Databases)

For Streamlit Cloud, add secrets in the dashboard:
1. Go to your app settings
2. Click "Secrets"
3. Add key-value pairs

For local development, create `.streamlit/secrets.toml`:
```toml
[usgs]
api_endpoint = "https://earthquake.usgs.gov/fdsnws/event/1/query"
```

---

## 📊 Using the Application

### Home Page
- View quick demo comparing random vs. tidal-clustered earthquakes
- Understand the theory behind tidal-seismic correlations

### Analysis Page
1. Select data source (Synthetic, CSV upload, or USGS API)
2. Configure filters (magnitude, depth)
3. Click "Run Chi-Square Analysis"
4. View results and visualizations

### ML Prediction Page
1. Ensure data is loaded from Analysis page
2. Click "Train Model"
3. Watch real-time training progress
4. View final metrics and feature importance

### Results Page
- View comprehensive dashboard
- Export data as CSV
- Export results as JSON

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'streamlit'"

```bash
pip install streamlit
# or reinstall all requirements
pip install -r requirements.txt
```

### Port 8501 already in use

```bash
# Find and kill the process
lsof -i :8501
kill -9 <PID>

# Or run on different port
streamlit run app.py --server.port 8502
```

### Docker build fails

```bash
# Clean Docker cache
docker system prune -a

# Rebuild without cache
docker-compose build --no-cache
```

### Streamlit Cloud deployment fails

1. Check logs in Streamlit Cloud dashboard
2. Ensure `requirements.txt` has all dependencies
3. Check Python version compatibility

### "TensorFlow not available" warning

This is normal if TensorFlow isn't installed. The app runs in simulation mode for ML features. To enable full ML:

```bash
pip install tensorflow>=2.13.0
```

---

## 📁 Project Structure

```
tidal_seismic_app/
│
├── app.py                    # Main Streamlit application (700+ lines)
├── ml_module.py              # LSTM model and utilities
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
├── Dockerfile                # Docker image configuration
├── docker-compose.yml        # Docker orchestration
│
├── .streamlit/
│   ├── config.toml           # Streamlit configuration
│   └── secrets.toml.template # Secrets template
│
└── data/                     # (Optional) Sample datasets
    └── sample_earthquakes.csv
```

---

## 🔗 Quick Commands Reference

| Task | Command |
|------|---------|
| Run locally | `streamlit run app.py` |
| Run with Docker | `docker-compose up` |
| Stop Docker | `docker-compose down` |
| Install deps | `pip install -r requirements.txt` |
| Build Docker image | `docker build -t tidal-seismic-ai .` |
| View Docker logs | `docker-compose logs -f` |
| Push to GitHub | `git add . && git commit -m "msg" && git push` |

---

## 🎉 Success!

You now have TidalSeismic AI running! Here's what you can do:

1. **Explore the demo** on the Home page
2. **Run analysis** with synthetic data or your own CSV
3. **Train the ML model** to predict earthquake probability
4. **Export results** for your research or portfolio

### Next Steps

- [ ] Upload your own earthquake data (CSV)
- [ ] Try different regions (Japan, Chile have high seismicity)
- [ ] Experiment with magnitude/depth filters
- [ ] Share your deployed app URL on LinkedIn!

---

## 📧 Support

If you encounter issues:

1. Check the Troubleshooting section above
2. Search existing GitHub Issues
3. Create a new Issue with:
   - Your OS and Python version
   - Error message (full traceback)
   - Steps to reproduce

---

*Happy analyzing! 🌊🔬*
