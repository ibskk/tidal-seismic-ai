# 🌊 TidalSeismic AI

**Detecting Lunar-Seismic Correlations with Artificial Intelligence**

A professional AI application for analyzing correlations between tidal cycles (lunar phases) and seismic activity. Built with Streamlit for an interactive web interface.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Overview

TidalSeismic AI addresses a genuinely underexplored area in geophysics: the relationship between lunar tidal cycles and earthquake activity. While tidal stress (~1-10 kPa) is small compared to plate tectonic stresses, evidence suggests it may modulate earthquake timing, particularly for:

- Shallow thrust earthquakes
- Mid-ocean ridge seismicity
- Volcanic/geothermal activity

This application provides tools to:
- **Analyze** earthquake catalogs for lunar phase clustering
- **Visualize** tidal-seismic patterns
- **Predict** earthquake probability using LSTM models
- **Export** results for further research

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/tidal-seismic-ai.git
cd tidal-seismic-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Features

### 1. Statistical Analysis
- Chi-square test for non-uniform phase distribution
- Configurable magnitude and depth filters
- Interactive visualizations with Plotly

### 2. Machine Learning
- LSTM model for earthquake probability prediction
- Feature engineering (tidal stress, derivatives, rolling statistics)
- Real-time training visualization

### 3. Data Sources
- **Synthetic Demo**: Generate test data with configurable tidal effects
- **CSV Upload**: Use your own earthquake catalog
- **USGS API**: Fetch real earthquake data (requires network)

### 4. Export & Reporting
- Download filtered data as CSV
- Export analysis results as JSON
- Interactive dashboard for presentation

## 🔬 Methodology

### Lunar Phase Calculation
```python
def calculate_lunar_phase(date):
    """Calculate lunar phase (0-29.53 days) for a given date."""
    known_new_moon = datetime(2000, 1, 6, 18, 14)
    lunar_cycle = 29.53058867
    days_since = (date - known_new_moon).total_seconds() / 86400
    return days_since % lunar_cycle
```

### Statistical Test
We use Chi-square goodness-of-fit to test if earthquakes are uniformly distributed:

- **H₀**: Earthquakes occur randomly (no tidal effect)
- **H₁**: Earthquakes cluster at specific lunar phases

A p-value < 0.05 suggests statistically significant tidal modulation.

### Tidal Stress Index
```python
def get_tidal_stress_index(phase):
    """Maximum at new/full moon (spring tides), minimum at quarters."""
    return abs(np.cos(2 * np.pi * phase / 29.53))
```

## 📁 Project Structure

```
tidal-seismic-ai/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Sample datasets
│   └── sample_earthquakes.csv
├── models/               # Trained ML models
└── docs/                 # Additional documentation
```

## 🧪 Example Results

### Scenario 1: No Tidal Effect
- Earthquakes uniformly distributed
- p-value = 0.59 (not significant)

### Scenario 2: Weak Tidal Effect  
- Slight clustering at spring tides
- p-value < 0.0001 (significant)

### Scenario 3: Strong Tidal Effect
- Clear peaks at New Moon and Full Moon
- χ² = 540.68, p-value < 0.0001

## 📚 Scientific Background

### Key References

1. **Tolstoy et al. (2002)** - "A sea-floor spreading event captured by seismometers" - Mid-ocean ridge seismicity correlates with tides

2. **Cochran et al. (2004)** - "Earth tides can trigger shallow thrust fault earthquakes" - Phase preference in shallow events

3. **Tanaka et al. (2004)** - "Tidal triggering of earthquakes in Japan related to the regional tectonic stress" - Regional variation in tidal sensitivity

### Why This Matters

- **Earthquake forecasting**: Understanding tidal modulation could improve probabilistic seismic hazard assessment
- **Fault mechanics**: Reveals stress conditions near failure threshold
- **Volcanic monitoring**: Similar tidal effects observed in volcanic systems

## 🛠️ Development

### Running Tests
```bash
pytest tests/
```

### Code Style
```bash
black app.py
flake8 app.py
```

## 📈 Future Roadmap

- [ ] Integration with real-time USGS feed
- [ ] Regional sensitivity mapping
- [ ] Coulomb stress calculations
- [ ] Multi-signal fusion (GPS, strain, etc.)
- [ ] Deployment to Streamlit Cloud

## 👤 Author

**Ibrahim Sheikh**
- Generative AI Specialist
- Portfolio: [Your Portfolio URL]
- LinkedIn: [Your LinkedIn]

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- USGS Earthquake Hazards Program for data access
- Streamlit team for the excellent framework
- Research community for foundational tidal-seismic studies

---

*Built with ❤️ for advancing earthquake science through AI*
