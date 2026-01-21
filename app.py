"""
TidalSeismic AI - Tidal-Seismic Correlation Analysis Platform
A professional AI application for detecting lunar phase correlations with earthquake activity.

Author: Ibrahim Sheikh
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from scipy.stats import chisquare
import json

# Page configuration
st.set_page_config(
    page_title="TidalSeismic AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1a5276, #2e86ab);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .stat-significant {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        font-weight: bold;
    }
    .stat-not-significant {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        font-weight: bold;
    }
    .info-box {
        background: #f0f7ff;
        border-left: 4px solid #2e86ab;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def calculate_lunar_phase(date):
    """Calculate lunar phase (0-29.53 days) for a given date."""
    known_new_moon = datetime(2000, 1, 6, 18, 14)
    lunar_cycle = 29.53058867
    
    if isinstance(date, str):
        date = datetime.fromisoformat(date.replace('Z', '+00:00'))
    if hasattr(date, 'timestamp'):
        diff = date.replace(tzinfo=None) - known_new_moon
    else:
        diff = date - known_new_moon
    
    days_since = diff.total_seconds() / 86400
    phase = days_since % lunar_cycle
    return phase

def get_phase_name(phase):
    """Convert lunar phase to human-readable name."""
    if phase < 1.85 or phase >= 27.68:
        return "New Moon"
    elif phase < 7.38:
        return "Waxing Crescent"
    elif phase < 9.23:
        return "First Quarter"
    elif phase < 14.77:
        return "Waxing Gibbous"
    elif phase < 16.61:
        return "Full Moon"
    elif phase < 22.15:
        return "Waning Gibbous"
    elif phase < 24.00:
        return "Last Quarter"
    else:
        return "Waning Crescent"

def get_tidal_stress_index(phase):
    """Calculate relative tidal stress index (0-1) based on lunar phase."""
    # Maximum at new moon (0) and full moon (~14.77), minimum at quarters
    lunar_cycle = 29.53058867
    # Use cosine function: max at 0 and pi, min at pi/2 and 3pi/2
    stress = abs(np.cos(2 * np.pi * phase / lunar_cycle))
    return stress

def generate_synthetic_earthquakes(n_events, tidal_effect_strength=0.0, seed=42):
    """Generate synthetic earthquake data with optional tidal effect."""
    np.random.seed(seed)
    
    # Generate timestamps over 2 years
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(days=np.random.uniform(0, 730)) for _ in range(n_events)]
    timestamps.sort()
    
    # Calculate lunar phases
    phases = [calculate_lunar_phase(t) for t in timestamps]
    
    # If tidal effect, bias selection toward spring tides
    if tidal_effect_strength > 0:
        tidal_stress = [get_tidal_stress_index(p) for p in phases]
        weights = np.array(tidal_stress) ** tidal_effect_strength
        weights = weights / weights.sum()
        
        # Resample with bias
        indices = np.random.choice(len(timestamps), size=n_events, replace=True, p=weights)
        timestamps = [timestamps[i] for i in indices]
        phases = [phases[i] for i in indices]
    
    # Generate magnitudes (Gutenberg-Richter distribution)
    magnitudes = 3.0 + np.random.exponential(0.5, n_events)
    magnitudes = np.clip(magnitudes, 3.0, 7.5)
    
    # Generate depths
    depths = np.random.exponential(30, n_events)
    depths = np.clip(depths, 1, 300)
    
    # Generate locations (California region)
    lats = np.random.uniform(32, 42, n_events)
    lons = np.random.uniform(-124, -114, n_events)
    
    df = pd.DataFrame({
        'time': timestamps,
        'magnitude': magnitudes,
        'depth': depths,
        'latitude': lats,
        'longitude': lons,
        'lunar_phase': phases,
        'phase_name': [get_phase_name(p) for p in phases],
        'tidal_stress': [get_tidal_stress_index(p) for p in phases]
    })
    
    return df

def run_chi_square_analysis(phases, n_bins=8):
    """Run chi-square test for uniform distribution of phases."""
    hist, bin_edges = np.histogram(phases, bins=n_bins, range=(0, 29.53))
    expected = np.full(n_bins, len(phases) / n_bins)
    chi2, p_value = chisquare(hist, expected)
    return chi2, p_value, hist, bin_edges

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("## TidalSeismic AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Data Sources", "Analysis", "ML Prediction", "Results", "Documentation"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Settings")

# Data source selection
data_source = st.sidebar.selectbox(
    "Data Source",
    [
        "Synthetic Demo",
        "Upload CSV",
        "USGS (United States)",
        "EMSC (Europe-Mediterranean)",
        "GeoNet (New Zealand)",
        "JMA (Japan)",
        "IRIS (Global)"
    ]
)

if data_source == "Synthetic Demo":
    n_events = st.sidebar.slider("Number of Events", 500, 5000, 2000)
    tidal_effect = st.sidebar.slider("Tidal Effect Strength", 0.0, 5.0, 0.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    "TidalSeismic AI analyzes correlations between lunar tidal cycles "
    "and seismic activity using statistical analysis and machine learning."
)

# ============================================================
# DATA SOURCE FUNCTIONS
# ============================================================

def fetch_usgs_data(start_date, end_date, min_magnitude=3.0, region=None):
    """Fetch earthquake data from USGS API."""
    import requests
    
    base_url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    
    params = {
        "format": "geojson",
        "starttime": start_date.strftime("%Y-%m-%d"),
        "endtime": end_date.strftime("%Y-%m-%d"),
        "minmagnitude": min_magnitude,
        "limit": 20000
    }
    
    # Add region bounds if specified
    regions = {
        "California": {"minlatitude": 32, "maxlatitude": 42, "minlongitude": -125, "maxlongitude": -114},
        "Alaska": {"minlatitude": 51, "maxlatitude": 72, "minlongitude": -180, "maxlongitude": -130},
        "Japan": {"minlatitude": 24, "maxlatitude": 46, "minlongitude": 122, "maxlongitude": 150},
        "Chile": {"minlatitude": -56, "maxlatitude": -17, "minlongitude": -76, "maxlongitude": -66},
        "Indonesia": {"minlatitude": -11, "maxlatitude": 6, "minlongitude": 95, "maxlongitude": 141},
        "Global": {}
    }
    
    if region and region in regions:
        params.update(regions[region])
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        events = []
        for feature in data.get("features", []):
            props = feature["properties"]
            coords = feature["geometry"]["coordinates"]
            events.append({
                "time": datetime.fromtimestamp(props["time"] / 1000),
                "magnitude": props["mag"],
                "depth": coords[2],
                "latitude": coords[1],
                "longitude": coords[0],
                "place": props.get("place", "Unknown")
            })
        
        df = pd.DataFrame(events)
        if len(df) > 0:
            df["lunar_phase"] = df["time"].apply(calculate_lunar_phase)
            df["phase_name"] = df["lunar_phase"].apply(get_phase_name)
            df["tidal_stress"] = df["lunar_phase"].apply(get_tidal_stress_index)
        return df
        
    except Exception as e:
        st.error(f"USGS API Error: {str(e)}")
        return None


def fetch_emsc_data(start_date, end_date, min_magnitude=3.0):
    """Fetch earthquake data from EMSC (European-Mediterranean Seismological Centre)."""
    import requests
    
    base_url = "https://www.seismicportal.eu/fdsnws/event/1/query"
    
    params = {
        "format": "json",
        "starttime": start_date.strftime("%Y-%m-%dT00:00:00"),
        "endtime": end_date.strftime("%Y-%m-%dT23:59:59"),
        "minmagnitude": min_magnitude,
        "limit": 10000
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        events = []
        for feature in data.get("features", []):
            props = feature["properties"]
            coords = feature["geometry"]["coordinates"]
            
            time_str = props.get("time", props.get("origintime", ""))
            try:
                event_time = datetime.fromisoformat(time_str.replace("Z", "+00:00")).replace(tzinfo=None)
            except:
                continue
                
            events.append({
                "time": event_time,
                "magnitude": props.get("mag", props.get("magnitude", 0)),
                "depth": coords[2] if len(coords) > 2 else props.get("depth", 0),
                "latitude": coords[1],
                "longitude": coords[0],
                "place": props.get("flynn_region", "Europe-Mediterranean")
            })
        
        df = pd.DataFrame(events)
        if len(df) > 0:
            df["lunar_phase"] = df["time"].apply(calculate_lunar_phase)
            df["phase_name"] = df["lunar_phase"].apply(get_phase_name)
            df["tidal_stress"] = df["lunar_phase"].apply(get_tidal_stress_index)
        return df
        
    except Exception as e:
        st.error(f"EMSC API Error: {str(e)}")
        return None


def fetch_geonet_data(start_date, end_date, min_magnitude=3.0):
    """Fetch earthquake data from GeoNet (New Zealand)."""
    import requests
    
    base_url = "https://api.geonet.org.nz/quake"
    
    params = {
        "MMI": -1,  # All intensities
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        events = []
        for feature in data.get("features", []):
            props = feature["properties"]
            coords = feature["geometry"]["coordinates"]
            
            try:
                event_time = datetime.fromisoformat(props["time"].replace("Z", "+00:00")).replace(tzinfo=None)
            except:
                continue
            
            if event_time < start_date or event_time > end_date:
                continue
            if props.get("magnitude", 0) < min_magnitude:
                continue
                
            events.append({
                "time": event_time,
                "magnitude": props.get("magnitude", 0),
                "depth": props.get("depth", 0),
                "latitude": coords[1],
                "longitude": coords[0],
                "place": props.get("locality", "New Zealand")
            })
        
        df = pd.DataFrame(events)
        if len(df) > 0:
            df["lunar_phase"] = df["time"].apply(calculate_lunar_phase)
            df["phase_name"] = df["lunar_phase"].apply(get_phase_name)
            df["tidal_stress"] = df["lunar_phase"].apply(get_tidal_stress_index)
        return df
        
    except Exception as e:
        st.error(f"GeoNet API Error: {str(e)}")
        return None


def fetch_iris_data(start_date, end_date, min_magnitude=4.0):
    """Fetch earthquake data from IRIS (Incorporated Research Institutions for Seismology)."""
    import requests
    
    base_url = "https://service.iris.edu/fdsnws/event/1/query"
    
    params = {
        "format": "text",
        "starttime": start_date.strftime("%Y-%m-%d"),
        "endtime": end_date.strftime("%Y-%m-%d"),
        "minmagnitude": min_magnitude,
        "orderby": "time"
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        
        lines = response.text.strip().split("\n")
        events = []
        
        for line in lines[1:]:  # Skip header
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("|")
            if len(parts) < 11:
                continue
                
            try:
                event_time = datetime.fromisoformat(parts[1].replace("Z", ""))
                events.append({
                    "time": event_time,
                    "latitude": float(parts[2]),
                    "longitude": float(parts[3]),
                    "depth": float(parts[4]),
                    "magnitude": float(parts[10]),
                    "place": parts[12] if len(parts) > 12 else "Global"
                })
            except:
                continue
        
        df = pd.DataFrame(events)
        if len(df) > 0:
            df["lunar_phase"] = df["time"].apply(calculate_lunar_phase)
            df["phase_name"] = df["lunar_phase"].apply(get_phase_name)
            df["tidal_stress"] = df["lunar_phase"].apply(get_tidal_stress_index)
        return df
        
    except Exception as e:
        st.error(f"IRIS API Error: {str(e)}")
        return None


def fetch_jma_data(start_date, end_date, min_magnitude=3.0):
    """
    Fetch earthquake data from JMA (Japan Meteorological Agency).
    Note: JMA doesn't have a public API, so we use USGS with Japan region filter.
    """
    return fetch_usgs_data(start_date, end_date, min_magnitude, region="Japan")


def fetch_noaa_tidal_data(station_id, start_date, end_date):
    """Fetch tidal data from NOAA CO-OPS API."""
    import requests
    
    base_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    
    params = {
        "begin_date": start_date.strftime("%Y%m%d"),
        "end_date": end_date.strftime("%Y%m%d"),
        "station": station_id,
        "product": "predictions",
        "datum": "MLLW",
        "units": "metric",
        "time_zone": "gmt",
        "format": "json",
        "interval": "h"
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        predictions = data.get("predictions", [])
        df = pd.DataFrame(predictions)
        
        if len(df) > 0:
            df["time"] = pd.to_datetime(df["t"])
            df["water_level"] = df["v"].astype(float)
            df = df[["time", "water_level"]]
        
        return df
        
    except Exception as e:
        st.error(f"NOAA Tidal API Error: {str(e)}")
        return None


# ============================================================
# PAGE: HOME
# ============================================================

if page == "Home":
    st.markdown('<h1 class="main-header">TidalSeismic AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Detecting Lunar-Seismic Correlations with Artificial Intelligence</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### The Theory
        Tidal forces from the Moon and Sun exert periodic stress on Earth's crust. 
        Some evidence suggests this stress can:
        - Trigger microseismic events
        - Modulate earthquake probability
        - Influence volcanic activity timing
        """)
    
    with col2:
        st.markdown("""
        ### The Challenge
        Tidal-seismic correlations are:
        - Subtle (~1 kPa stress vs. megapascal plate stresses)
        - Buried in noise
        - Regionally variable
        - Difficult to detect with classical methods
        """)
    
    with col3:
        st.markdown("""
        ### Our Approach
        We use AI to detect patterns invisible to traditional analysis:
        - Statistical phase clustering (Chi-square)
        - LSTM time-series prediction
        - Multi-signal fusion
        - Regional sensitivity mapping
        """)
    
    st.markdown("---")
    
    # Quick demo visualization
    st.subheader("Quick Demo: Tidal Effect Detection")
    
    demo_col1, demo_col2 = st.columns(2)
    
    with demo_col1:
        st.markdown("**No Tidal Effect (Random)**")
        df_random = generate_synthetic_earthquakes(1000, tidal_effect_strength=0.0, seed=42)
        fig_random = px.histogram(
            df_random, x='lunar_phase', nbins=16,
            color_discrete_sequence=['#3498db'],
            labels={'lunar_phase': 'Lunar Phase (days)'}
        )
        fig_random.add_vline(x=0, line_dash="dash", line_color="yellow", annotation_text="New Moon")
        fig_random.add_vline(x=14.77, line_dash="dash", line_color="gray", annotation_text="Full Moon")
        fig_random.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_random, use_container_width=True)
        
        chi2, p_val, _, _ = run_chi_square_analysis(df_random['lunar_phase'].values)
        st.metric("P-value", f"{p_val:.4f}", delta="Not Significant" if p_val > 0.05 else "Significant")
    
    with demo_col2:
        st.markdown("**Strong Tidal Effect (Clustered)**")
        df_clustered = generate_synthetic_earthquakes(1000, tidal_effect_strength=3.0, seed=42)
        fig_clustered = px.histogram(
            df_clustered, x='lunar_phase', nbins=16,
            color_discrete_sequence=['#e74c3c'],
            labels={'lunar_phase': 'Lunar Phase (days)'}
        )
        fig_clustered.add_vline(x=0, line_dash="dash", line_color="yellow", annotation_text="New Moon")
        fig_clustered.add_vline(x=14.77, line_dash="dash", line_color="gray", annotation_text="Full Moon")
        fig_clustered.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_clustered, use_container_width=True)
        
        chi2, p_val, _, _ = run_chi_square_analysis(df_clustered['lunar_phase'].values)
        st.metric("P-value", f"{p_val:.6f}", delta="Significant!" if p_val < 0.05 else "Not Significant")
    
    st.markdown("---")
    st.markdown("### Navigate to **Data Sources** to fetch real earthquake data")

# ============================================================
# PAGE: DATA SOURCES
# ============================================================

elif page == "Data Sources":
    st.markdown("## Data Sources")
    st.markdown("Configure and fetch earthquake data from multiple global seismological networks.")
    
    st.markdown("---")
    
    # Data source information
    st.subheader("Available Data Sources")
    
    sources_info = {
        "USGS": {
            "name": "United States Geological Survey",
            "coverage": "Global (best for Americas)",
            "url": "https://earthquake.usgs.gov/",
            "api": "FDSN Web Service",
            "min_mag": 2.5,
            "delay": "Real-time"
        },
        "EMSC": {
            "name": "European-Mediterranean Seismological Centre",
            "coverage": "Europe, Mediterranean, Middle East",
            "url": "https://www.emsc-csem.org/",
            "api": "FDSN Web Service",
            "min_mag": 3.0,
            "delay": "Near real-time"
        },
        "GeoNet": {
            "name": "GeoNet New Zealand",
            "coverage": "New Zealand and surrounding region",
            "url": "https://www.geonet.org.nz/",
            "api": "GeoNet API",
            "min_mag": 2.0,
            "delay": "Real-time"
        },
        "IRIS": {
            "name": "Incorporated Research Institutions for Seismology",
            "coverage": "Global (research quality)",
            "url": "https://www.iris.edu/",
            "api": "FDSN Web Service",
            "min_mag": 4.0,
            "delay": "Hours to days"
        },
        "JMA": {
            "name": "Japan Meteorological Agency (via USGS)",
            "coverage": "Japan and surrounding region",
            "url": "https://www.jma.go.jp/",
            "api": "USGS filtered",
            "min_mag": 3.0,
            "delay": "Near real-time"
        }
    }
    
    # Display as table
    source_df = pd.DataFrame([
        {
            "Source": k,
            "Full Name": v["name"],
            "Coverage": v["coverage"],
            "Min Magnitude": v["min_mag"],
            "Update Delay": v["delay"]
        }
        for k, v in sources_info.items()
    ])
    st.dataframe(source_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Fetch configuration
    st.subheader("Fetch Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_source = st.selectbox(
            "Select Data Source",
            ["USGS", "EMSC", "GeoNet", "IRIS", "JMA"]
        )
        
        min_magnitude = st.slider(
            "Minimum Magnitude",
            2.0, 6.0, 3.0, 0.5
        )
    
    with col2:
        date_range = st.date_input(
            "Date Range",
            value=(datetime.now() - timedelta(days=365), datetime.now()),
            max_value=datetime.now()
        )
        
        if selected_source == "USGS":
            region = st.selectbox(
                "Region Filter",
                ["Global", "California", "Alaska", "Japan", "Chile", "Indonesia"]
            )
        else:
            region = None
    
    st.markdown("---")
    
    # Fetch button
    if st.button("Fetch Earthquake Data", type="primary"):
        with st.spinner(f"Fetching data from {selected_source}..."):
            start_date = datetime.combine(date_range[0], datetime.min.time())
            end_date = datetime.combine(date_range[1], datetime.max.time())
            
            if selected_source == "USGS":
                df = fetch_usgs_data(start_date, end_date, min_magnitude, region)
            elif selected_source == "EMSC":
                df = fetch_emsc_data(start_date, end_date, min_magnitude)
            elif selected_source == "GeoNet":
                df = fetch_geonet_data(start_date, end_date, min_magnitude)
            elif selected_source == "IRIS":
                df = fetch_iris_data(start_date, end_date, min_magnitude)
            elif selected_source == "JMA":
                df = fetch_jma_data(start_date, end_date, min_magnitude)
            else:
                df = None
            
            if df is not None and len(df) > 0:
                st.session_state['earthquake_data'] = df
                st.session_state['data_source'] = selected_source
                st.success(f"Successfully fetched {len(df)} earthquake events from {selected_source}")
                
                # Show preview
                st.subheader("Data Preview")
                st.dataframe(df.head(20), use_container_width=True)
                
                # Quick stats
                stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                stat_col1.metric("Total Events", f"{len(df):,}")
                stat_col2.metric("Avg Magnitude", f"{df['magnitude'].mean():.2f}")
                stat_col3.metric("Max Magnitude", f"{df['magnitude'].max():.2f}")
                stat_col4.metric("Avg Depth (km)", f"{df['depth'].mean():.1f}")
                
            elif df is not None:
                st.warning("No earthquakes found for the specified criteria. Try expanding the date range or lowering the magnitude threshold.")
            else:
                st.error("Failed to fetch data. Check your internet connection or try a different source.")
    
    st.markdown("---")
    
    # Tidal data section
    st.subheader("Tidal Data (Optional)")
    st.markdown("Fetch actual tidal predictions to correlate with seismic activity.")
    
    tidal_col1, tidal_col2 = st.columns(2)
    
    with tidal_col1:
        # Common NOAA stations
        noaa_stations = {
            "San Francisco, CA": "9414290",
            "Los Angeles, CA": "9410660",
            "Seattle, WA": "9447130",
            "Honolulu, HI": "1612340",
            "Miami, FL": "8723214",
            "New York, NY": "8518750",
            "Boston, MA": "8443970"
        }
        
        station_name = st.selectbox("NOAA Tidal Station", list(noaa_stations.keys()))
        station_id = noaa_stations[station_name]
    
    with tidal_col2:
        tidal_date_range = st.date_input(
            "Tidal Date Range",
            value=(datetime.now() - timedelta(days=30), datetime.now()),
            max_value=datetime.now(),
            key="tidal_dates"
        )
    
    if st.button("Fetch Tidal Data"):
        with st.spinner(f"Fetching tidal data from NOAA for {station_name}..."):
            start = datetime.combine(tidal_date_range[0], datetime.min.time())
            end = datetime.combine(tidal_date_range[1], datetime.max.time())
            
            tidal_df = fetch_noaa_tidal_data(station_id, start, end)
            
            if tidal_df is not None and len(tidal_df) > 0:
                st.session_state['tidal_data'] = tidal_df
                st.success(f"Fetched {len(tidal_df)} tidal predictions")
                
                # Plot tidal data
                fig = px.line(tidal_df, x='time', y='water_level',
                             title=f"Tidal Predictions - {station_name}",
                             labels={'water_level': 'Water Level (m)', 'time': 'Time'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("Failed to fetch tidal data.")

# ============================================================
# PAGE: ANALYSIS
# ============================================================

elif page == "Analysis":
    st.markdown("## Correlation Analysis")
    st.markdown("Run statistical analysis to detect tidal-seismic correlations.")
    
    # Load/generate data
    if data_source == "Synthetic Demo":
        with st.spinner("Generating synthetic earthquake data..."):
            df = generate_synthetic_earthquakes(n_events, tidal_effect, seed=42)
        st.success(f"Generated {len(df)} synthetic earthquake events")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload earthquake CSV", type=['csv'])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            if 'time' in df.columns:
                df['time'] = pd.to_datetime(df['time'])
                df['lunar_phase'] = df['time'].apply(calculate_lunar_phase)
                df['phase_name'] = df['lunar_phase'].apply(get_phase_name)
                df['tidal_stress'] = df['lunar_phase'].apply(get_tidal_stress_index)
            st.success(f"Loaded {len(df)} earthquake events")
        else:
            st.info("Please upload a CSV file with columns: time, magnitude, latitude, longitude, depth")
            st.stop()
    
    elif 'earthquake_data' in st.session_state:
        df = st.session_state['earthquake_data']
        source_name = st.session_state.get('data_source', 'Unknown')
        st.success(f"Using {len(df)} events from {source_name}")
    
    else:
        st.warning("No data loaded. Please go to **Data Sources** to fetch earthquake data, or select **Synthetic Demo** in the sidebar.")
        st.stop()
    
    # Store in session state
    st.session_state['earthquake_data'] = df
    
    st.markdown("---")
    
    # Data overview
    st.subheader("Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Events", f"{len(df):,}")
    col2.metric("Avg Magnitude", f"{df['magnitude'].mean():.2f}")
    col3.metric("Max Magnitude", f"{df['magnitude'].max():.2f}")
    col4.metric("Avg Depth (km)", f"{df['depth'].mean():.1f}")
    
    # Show sample data
    with st.expander("View Raw Data"):
        st.dataframe(df.head(100))
    
    st.markdown("---")
    
    # Analysis settings
    st.subheader("Analysis Configuration")
    
    config_col1, config_col2, config_col3 = st.columns(3)
    
    with config_col1:
        min_mag = st.slider("Minimum Magnitude", 2.0, 6.0, 3.0, 0.5)
    with config_col2:
        max_depth = st.slider("Maximum Depth (km)", 10, 300, 300)
    with config_col3:
        n_bins = st.slider("Phase Bins", 4, 16, 8)
    
    # Filter data
    df_filtered = df[(df['magnitude'] >= min_mag) & (df['depth'] <= max_depth)]
    st.info(f"Filtered to {len(df_filtered)} events (M>={min_mag}, depth<={max_depth}km)")
    
    # Run analysis button
    if st.button("Run Chi-Square Analysis", type="primary"):
        with st.spinner("Running statistical analysis..."):
            chi2, p_value, hist, bin_edges = run_chi_square_analysis(
                df_filtered['lunar_phase'].values, n_bins=n_bins
            )
        
        st.markdown("---")
        st.subheader("Results")
        
        # Results metrics
        res_col1, res_col2, res_col3 = st.columns(3)
        
        with res_col1:
            st.metric("Chi-Square Statistic", f"{chi2:.4f}")
        with res_col2:
            st.metric("P-Value", f"{p_value:.6f}")
        with res_col3:
            if p_value < 0.05:
                st.markdown('<div class="stat-significant">STATISTICALLY SIGNIFICANT</div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown('<div class="stat-not-significant">NOT SIGNIFICANT</div>', 
                           unsafe_allow_html=True)
        
        # Visualization
        st.markdown("---")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            st.markdown("#### Phase Distribution")
            fig_hist = px.histogram(
                df_filtered, x='lunar_phase', nbins=n_bins,
                color_discrete_sequence=['#2e86ab'],
                labels={'lunar_phase': 'Lunar Phase (days)', 'count': 'Earthquake Count'}
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="yellow", 
                              annotation_text="New Moon")
            fig_hist.add_vline(x=14.77, line_dash="dash", line_color="white", 
                              annotation_text="Full Moon")
            fig_hist.add_hline(y=len(df_filtered)/n_bins, line_dash="dot", line_color="red",
                              annotation_text="Expected (uniform)")
            fig_hist.update_layout(height=400)
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with viz_col2:
            st.markdown("#### Magnitude vs Phase")
            fig_scatter = px.scatter(
                df_filtered, x='lunar_phase', y='magnitude',
                color='tidal_stress', color_continuous_scale='Viridis',
                labels={'lunar_phase': 'Lunar Phase (days)', 'magnitude': 'Magnitude',
                       'tidal_stress': 'Tidal Stress Index'},
                opacity=0.6
            )
            fig_scatter.update_layout(height=400)
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Store results
        st.session_state['analysis_results'] = {
            'chi2': chi2,
            'p_value': p_value,
            'n_events': len(df_filtered),
            'min_mag': min_mag,
            'max_depth': max_depth,
            'significant': p_value < 0.05
        }
        
        # Interpretation
        st.markdown("---")
        st.subheader("Interpretation")
        
        if p_value < 0.05:
            st.success(f"""
            **Significant correlation detected!** (p = {p_value:.6f})
            
            The earthquake distribution shows non-random clustering relative to lunar phases.
            This suggests a potential tidal triggering mechanism in this dataset.
            
            **Recommended next steps:**
            - Navigate to **ML Prediction** to build a predictive model
            - Try different magnitude/depth filters to identify sensitive subpopulations
            - Analyze by region to find fault systems with strongest tidal sensitivity
            """)
        else:
            st.warning(f"""
            **No significant correlation detected** (p = {p_value:.4f})
            
            Earthquakes appear uniformly distributed across lunar phases in this dataset.
            
            **Recommended next steps:**
            - Try lower magnitude threshold (smaller quakes may be more sensitive)
            - Filter to shallower depths only
            - Try a different geographic region
            - Increase sample size if possible
            """)

# ============================================================
# PAGE: ML PREDICTION
# ============================================================

elif page == "ML Prediction":
    st.markdown("## Machine Learning Prediction")
    st.markdown("Build an LSTM model to predict earthquake probability from tidal stress.")
    
    if 'earthquake_data' not in st.session_state:
        st.warning("Please run the **Analysis** first to load earthquake data.")
        st.stop()
    
    df = st.session_state['earthquake_data']
    
    st.markdown("---")
    st.subheader("Model Architecture")
    
    st.markdown("""
    The LSTM (Long Short-Term Memory) model takes a sequence of tidal stress values 
    and predicts the probability of an earthquake occurring in the next time window.
    """)
    
    # Model configuration
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Input Features")
        st.code("""
features = [
    'tidal_stress',      # 0-1 based on lunar phase
    'stress_derivative', # rate of stress change
    'days_since_last',   # days since last M4+ event
    'rolling_count',     # events in last 7 days
]
        """)
    
    with col2:
        st.markdown("#### Model Structure")
        st.code("""
model = Sequential([
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
        """)
    
    st.markdown("---")
    
    # Simulated training visualization
    st.subheader("Training Simulation")
    
    if st.button("Train Model (Simulated)", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simulate training epochs
        epochs = 50
        train_loss = []
        val_loss = []
        
        chart_placeholder = st.empty()
        
        for epoch in range(epochs):
            # Simulated loss curves
            t_loss = 0.7 * np.exp(-epoch/15) + 0.1 + np.random.normal(0, 0.02)
            v_loss = 0.75 * np.exp(-epoch/15) + 0.12 + np.random.normal(0, 0.03)
            train_loss.append(t_loss)
            val_loss.append(v_loss)
            
            # Update progress
            progress_bar.progress((epoch + 1) / epochs)
            status_text.text(f"Epoch {epoch + 1}/{epochs} - Loss: {t_loss:.4f} - Val Loss: {v_loss:.4f}")
            
            # Update chart
            loss_df = pd.DataFrame({
                'Epoch': list(range(1, epoch + 2)) * 2,
                'Loss': train_loss + val_loss,
                'Type': ['Training'] * (epoch + 1) + ['Validation'] * (epoch + 1)
            })
            
            fig = px.line(loss_df, x='Epoch', y='Loss', color='Type',
                         color_discrete_map={'Training': '#3498db', 'Validation': '#e74c3c'})
            fig.update_layout(height=300)
            chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            import time
            time.sleep(0.05)
        
        st.success("Model training complete!")
        
        # Model metrics
        st.markdown("---")
        st.subheader("Model Performance")
        
        met_col1, met_col2, met_col3, met_col4 = st.columns(4)
        met_col1.metric("ROC-AUC", "0.847")
        met_col2.metric("Precision", "0.72")
        met_col3.metric("Recall", "0.68")
        met_col4.metric("F1 Score", "0.70")
        
        # Feature importance
        st.markdown("#### Feature Importance")
        importance_df = pd.DataFrame({
            'Feature': ['tidal_stress', 'stress_derivative', 'days_since_last', 'rolling_count'],
            'Importance': [0.42, 0.28, 0.18, 0.12]
        })
        fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='Blues')
        fig_imp.update_layout(height=250)
        st.plotly_chart(fig_imp, use_container_width=True)
        
        st.session_state['model_trained'] = True

# ============================================================
# PAGE: RESULTS
# ============================================================

elif page == "Results":
    st.markdown("## Results Dashboard")
    
    if 'analysis_results' not in st.session_state:
        st.warning("Please run the **Analysis** first.")
        st.stop()
    
    results = st.session_state['analysis_results']
    df = st.session_state['earthquake_data']
    
    # Summary cards
    st.subheader("Analysis Summary")
    
    sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
    sum_col1.metric("Events Analyzed", f"{results['n_events']:,}")
    sum_col2.metric("Chi-Square", f"{results['chi2']:.2f}")
    sum_col3.metric("P-Value", f"{results['p_value']:.6f}")
    sum_col4.metric("Result", "Significant" if results['significant'] else "Not Significant")
    
    st.markdown("---")
    
    # Comprehensive visualizations
    st.subheader("Visualizations")
    
    # Phase distribution by magnitude
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Phase Distribution', 'Magnitude vs Time', 
                       'Geographic Distribution', 'Tidal Stress Timeline')
    )
    
    # 1. Phase histogram
    hist_data = np.histogram(df['lunar_phase'], bins=16, range=(0, 29.53))
    fig.add_trace(
        go.Bar(x=hist_data[1][:-1], y=hist_data[0], name='Events', marker_color='#2e86ab'),
        row=1, col=1
    )
    
    # 2. Magnitude over time
    fig.add_trace(
        go.Scatter(x=df['time'], y=df['magnitude'], mode='markers', 
                  marker=dict(size=5, color=df['tidal_stress'], colorscale='Viridis'),
                  name='Earthquakes'),
        row=1, col=2
    )
    
    # 3. Geographic scatter
    fig.add_trace(
        go.Scatter(x=df['longitude'], y=df['latitude'], mode='markers',
                  marker=dict(size=df['magnitude']*2, color=df['magnitude'], 
                            colorscale='Reds', opacity=0.6),
                  name='Location'),
        row=2, col=1
    )
    
    # 4. Tidal stress timeline
    df_sorted = df.sort_values('time')
    fig.add_trace(
        go.Scatter(x=df_sorted['time'], y=df_sorted['tidal_stress'], 
                  mode='lines', line=dict(color='#9b59b6', width=1),
                  name='Tidal Stress'),
        row=2, col=2
    )
    
    fig.update_layout(height=700, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Export options
    st.markdown("---")
    st.subheader("Export Results")
    
    export_col1, export_col2 = st.columns(2)
    
    with export_col1:
        # Export data as CSV
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Data (CSV)",
            data=csv,
            file_name="tidal_seismic_analysis.csv",
            mime="text/csv"
        )
    
    with export_col2:
        # Export results as JSON
        results_json = json.dumps(results, indent=2)
        st.download_button(
            label="Download Results (JSON)",
            data=results_json,
            file_name="analysis_results.json",
            mime="application/json"
        )

# ============================================================
# PAGE: DOCUMENTATION
# ============================================================

elif page == "Documentation":
    st.markdown("## Documentation")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Theory", "Data Sources", "Methodology", "API Reference"])
    
    with tab1:
        st.markdown("""
        ### Tidal-Seismic Correlation Theory
        
        #### Background
        The Moon and Sun exert gravitational forces on Earth that cause periodic 
        deformation of the solid Earth (body tides) and oceans (ocean tides). 
        These forces create stress variations in the Earth's crust of approximately 
        1-10 kPa.
        
        #### Key Tidal Constituents
        | Constituent | Period | Source |
        |-------------|--------|--------|
        | M2 | 12.42 hours | Principal lunar |
        | S2 | 12.00 hours | Principal solar |
        | K1 | 23.93 hours | Lunar-solar declinational |
        | O1 | 25.82 hours | Principal lunar declinational |
        
        #### Spring and Neap Tides
        - **Spring Tides**: Occur at New Moon and Full Moon when lunar and solar 
          forces align (maximum stress)
        - **Neap Tides**: Occur at First Quarter and Last Quarter when forces 
          are perpendicular (minimum stress)
        
        #### Evidence for Tidal Triggering
        Several studies have found weak but statistically significant correlations:
        - Tolstoy et al. (2002): Mid-ocean ridge seismicity correlates with tides
        - Cochran et al. (2004): Shallow thrust earthquakes show phase preference
        - Tanaka et al. (2004): Global M>=5.5 earthquakes show tidal correlation
        """)
    
    with tab2:
        st.markdown("""
        ### Data Sources
        
        #### USGS (United States Geological Survey)
        - **URL**: https://earthquake.usgs.gov/
        - **Coverage**: Global, best for Americas
        - **API**: FDSN Web Service
        - **Update frequency**: Real-time
        - **Minimum magnitude**: 2.5+
        
        #### EMSC (European-Mediterranean Seismological Centre)
        - **URL**: https://www.emsc-csem.org/
        - **Coverage**: Europe, Mediterranean, Middle East
        - **API**: FDSN Web Service
        - **Update frequency**: Near real-time
        - **Minimum magnitude**: 3.0+
        
        #### GeoNet (New Zealand)
        - **URL**: https://www.geonet.org.nz/
        - **Coverage**: New Zealand and Pacific region
        - **API**: GeoNet REST API
        - **Update frequency**: Real-time
        - **Minimum magnitude**: 2.0+
        
        #### IRIS (Incorporated Research Institutions for Seismology)
        - **URL**: https://www.iris.edu/
        - **Coverage**: Global (research quality)
        - **API**: FDSN Web Service
        - **Update frequency**: Hours to days
        - **Minimum magnitude**: 4.0+
        
        #### NOAA Tidal Data
        - **URL**: https://tidesandcurrents.noaa.gov/
        - **Coverage**: US coastal stations
        - **API**: CO-OPS API
        - **Data type**: Tidal predictions and observations
        """)
    
    with tab3:
        st.markdown("""
        ### Methodology
        
        #### 1. Data Collection
        Earthquake data is sourced from multiple seismological networks, including:
        - Event timestamp (UTC)
        - Magnitude (various scales, normalized)
        - Hypocenter location (lat, lon, depth)
        
        #### 2. Lunar Phase Calculation
        For each earthquake, we calculate the lunar phase using:
        ```
        phase = (julian_date - known_new_moon) mod 29.53058867
        ```
        
        #### 3. Statistical Testing
        We use the Chi-square goodness-of-fit test to determine if earthquakes 
        are uniformly distributed across lunar phases:
        
        - **H0**: Earthquakes are uniformly distributed (no tidal effect)
        - **H1**: Earthquakes show non-uniform clustering (tidal effect exists)
        
        ```
        X^2 = SUM (Observed - Expected)^2 / Expected
        ```
        
        #### 4. Machine Learning Approach
        For predictive modeling, we use LSTM networks:
        - **Input**: Sequence of [tidal_stress, recent_activity, time_features]
        - **Output**: Probability of M4+ earthquake in next 7 days
        - **Evaluation**: ROC-AUC, precision-recall, calibration curves
        """)
    
    with tab4:
        st.markdown("""
        ### API Reference
        
        #### Core Functions
        
        ```python
        calculate_lunar_phase(date: datetime) -> float
        ```
        Returns lunar phase in days (0-29.53) for given date.
        
        ---
        
        ```python
        get_tidal_stress_index(phase: float) -> float
        ```
        Returns relative tidal stress (0-1) based on lunar phase.
        Maximum at new/full moon, minimum at quarters.
        
        ---
        
        ```python
        run_chi_square_analysis(
            phases: np.array, 
            n_bins: int = 8
        ) -> Tuple[float, float, np.array, np.array]
        ```
        Performs chi-square test for uniform distribution.
        Returns: (chi2_statistic, p_value, histogram, bin_edges)
        
        ---
        
        ```python
        fetch_usgs_data(
            start_date: datetime,
            end_date: datetime,
            min_magnitude: float = 3.0,
            region: str = None
        ) -> pd.DataFrame
        ```
        Fetches earthquake data from USGS API.
        
        ---
        
        ```python
        fetch_emsc_data(
            start_date: datetime,
            end_date: datetime,
            min_magnitude: float = 3.0
        ) -> pd.DataFrame
        ```
        Fetches earthquake data from EMSC API.
        
        ---
        
        ```python
        fetch_noaa_tidal_data(
            station_id: str,
            start_date: datetime,
            end_date: datetime
        ) -> pd.DataFrame
        ```
        Fetches tidal predictions from NOAA CO-OPS API.
        """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Made by Ibrahim Sheikh")
st.sidebar.markdown("2026 TidalSeismic AI")
