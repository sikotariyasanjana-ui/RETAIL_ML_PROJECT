import streamlit as st
import joblib
import numpy as np

# 1. Page Configuration
st.set_page_config(
    page_title="Retail ML Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize page navigation in session state
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"

active_page = st.session_state.current_page

# 2. Inject Custom CSS for Premium Styling and Screenshot Matching
st.markdown(f"""
<style>
    /* Hide Streamlit components */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    
    /* Background styling */
    .stApp {{
        background-color: #f8f9fa;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }}
    
    /* Sidebar Card Layout */
    [data-testid="column"]:nth-of-type(1) > div {{
        background-color: #ffffff;
        border-radius: 8px;
        padding: 24px 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #e9ecef;
        margin-top: 40px;
    }}
    
    /* Dividers inside the sidebar menu card */
    [data-testid="column"]:nth-of-type(1) div[data-testid="stButton"]:nth-of-type(1) {{
        border-bottom: 1.5px solid #f1f3f5;
        padding-bottom: 8px;
        margin-bottom: 8px;
    }}
    [data-testid="column"]:nth-of-type(1) div[data-testid="stButton"]:nth-of-type(2) {{
        border-bottom: 1.5px solid #f1f3f5;
        padding-bottom: 8px;
        margin-bottom: 8px;
    }}
    
    /* Sidebar Buttons Base Styling */
    [data-testid="column"]:nth-of-type(1) button {{
        background-color: transparent !important;
        color: #495057 !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 14px 18px !important;
        font-weight: 500 !important;
        font-size: 16px !important;
        text-align: left !important;
        width: 100% !important;
        justify-content: flex-start !important;
        display: flex !important;
        align-items: center !important;
        box-shadow: none !important;
        transition: all 0.2s ease-in-out;
    }}
    
    /* Hover state for inactive sidebar buttons */
    [data-testid="column"]:nth-of-type(1) button:hover {{
        background-color: #f8f9fa !important;
        color: #ff4b4b !important;
    }}
    
    /* Active Button Overrides based on page state */
    [data-testid="column"]:nth-of-type(1) div[data-testid="stButton"]:nth-of-type(1) button {{
        background-color: {"#ff4b4b" if active_page == "Home" else "transparent"} !important;
        color: {"#ffffff" if active_page == "Home" else "#495057"} !important;
    }}
    [data-testid="column"]:nth-of-type(1) div[data-testid="stButton"]:nth-of-type(2) button {{
        background-color: {"#ff4b4b" if active_page == "Clustering" else "transparent"} !important;
        color: {"#ffffff" if active_page == "Clustering" else "#495057"} !important;
    }}
    [data-testid="column"]:nth-of-type(1) div[data-testid="stButton"]:nth-of-type(3) button {{
        background-color: {"#ff4b4b" if active_page == "Recommendation" else "transparent"} !important;
        color: {"#ffffff" if active_page == "Recommendation" else "#495057"} !important;
    }}
    
    /* Main Content Area Styling */
    [data-testid="column"]:nth-of-type(2) {{
        margin-top: 40px;
        padding-left: 30px;
    }}
    
    /* Custom Red-bordered Action Buttons in Main Content */
    [data-testid="column"]:nth-of-type(2) button {{
        background-color: #ffffff !important;
        color: #ff4b4b !important;
        border: 1.5px solid #ff7a7a !important;
        border-radius: 6px !important;
        padding: 8px 20px !important;
        font-weight: 500 !important;
        font-size: 15px !important;
        transition: all 0.2s ease;
        box-shadow: none !important;
    }}
    
    [data-testid="column"]:nth-of-type(2) button:hover {{
        background-color: #ff4b4b !important;
        color: #ffffff !important;
        border-color: #ff4b4b !important;
    }}
    
    /* Custom Styling for Input Boxes (Light grayish-blue background) */
    div[data-baseweb="input"], div[data-baseweb="select"], .stSelectbox div[role="combobox"] {{
        background-color: #edf0f5 !important;
        border-radius: 6px !important;
        border: none !important;
    }}
    
    /* Input Label Styling */
    label[data-testid="stWidgetLabel"] p {{
        font-size: 14px !important;
        color: #495057 !important;
        font-weight: 500 !important;
    }}
    
    /* Custom Header Styles */
    .page-header {{
        font-size: 32px;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 24px;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }}
    
    /* Green cluster index box */
    .cluster-badge {{
        background-color: #e6f4ea;
        color: #137333;
        padding: 4px 10px;
        border-radius: 4px;
        display: inline-block;
        font-weight: bold;
        font-size: 16px;
        border: 1px solid #c2e7c9;
        margin-top: 15px;
        margin-bottom: 8px;
    }}
    
    /* Segment text message */
    .segment-result {{
        font-size: 16px;
        color: #212529;
        font-weight: 500;
    }}
    
    /* Recommended products list */
    .rec-item {{
        font-size: 16px;
        color: #2b3a4a;
        font-weight: 600;
        margin-bottom: 12px;
        text-transform: uppercase;
    }}
    
    /* Home page card */
    .home-card {{
        background-color: #ffffff;
        border-radius: 8px;
        padding: 24px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #e9ecef;
        margin-bottom: 20px;
    }}
</style>
""", unsafe_allow_html=True)

# 3. Model Loading Helper (Cached for performance)
@st.cache_resource
def load_ml_models():
    scaler = joblib.load("models/scaler.joblib")
    kmeans = joblib.load("models/kmeans_model.joblib")
    product_names = joblib.load("models/product_names.joblib")
    similarity = joblib.load("models/similarity_matrix.joblib")
    return scaler, kmeans, product_names, similarity

try:
    scaler, kmeans, product_names, similarity_matrix = load_ml_models()
except Exception as e:
    st.error(f"Error loading model files: {e}. Please ensure train_models.py has been executed.")
    scaler, kmeans, product_names, similarity_matrix = None, None, None, None

# 4. Two-Column Layout (col1: Sidebar menu, col2: Main content)
col1, col2 = st.columns([1.1, 3.5])

# LEFT COLUMN: Custom Sidebar Menu Card
with col1:
    # Render the card elements
    # We use emojis that resemble the icons in the screenshot:
    # - Home: Screen Monitor (💻)
    # - Clustering: Calendar (📅)
    # - Recommendation: Chart/List (📰 or 📊)
    if st.button("💻 Home", key="btn_nav_home", use_container_width=True):
        st.session_state.current_page = "Home"
        st.rerun()
        
    if st.button("📅 Clustering", key="btn_nav_clustering", use_container_width=True):
        st.session_state.current_page = "Clustering"
        st.rerun()
        
    if st.button("📊 Recommendation", key="btn_nav_recommendation", use_container_width=True):
        st.session_state.current_page = "Recommendation"
        st.rerun()

# RIGHT COLUMN: Main Page Content Views
with col2:
    if st.session_state.current_page == "Home":
        st.markdown('<div class="page-header">Online Retail Analytics Dashboard</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="home-card">
            <h3 style="color:#ff4b4b; margin-top:0;">Welcome to the Retail ML Suite</h3>
            <p style="color:#495057; font-size:15px; line-height:1.6;">
                This workspace provides predictive analytical tools built using transaction data from the Online Retail dataset.
            </p>
            <hr style="border: 0; border-top: 1px solid #f1f3f5; margin: 20px 0;">
            <h4 style="margin-bottom:10px;">Available Analytics Tools:</h4>
            <ul style="color:#495057; font-size:15px; line-height:1.8; padding-left:20px;">
                <li><strong>Customer Segmentation (Clustering):</strong> Predicts customer groupings (e.g. Occasional Shopper, High Value Customer) using RFM (Recency, Frequency, Monetary) metrics and KMeans clustering.</li>
                <li><strong>Product Recommender:</strong> Suggests top matching products based on item-to-item collaborative filtering and transactional similarity.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.current_page == "Clustering":
        st.markdown('<div class="page-header">Customer Segmentation</div>', unsafe_allow_html=True)
        
        # Input widgets
        recency = st.number_input(
            "Recency (days since last purchase)",
            min_value=0,
            value=325,
            step=1
        )
        
        frequency = st.number_input(
            "Frequency (number of purchases)",
            min_value=1,
            value=1,
            step=1
        )
        
        monetary = st.number_input(
            "Monetary (total spend)",
            min_value=0.0,
            value=765322.00,
            step=100.0,
            format="%.2f"
        )
        
        if st.button("Predict Segment"):
            if scaler is not None and kmeans is not None:
                try:
                    # Prepare scaled input
                    input_data = np.array([[recency, frequency, monetary]])
                    scaled_data = scaler.transform(input_data)
                    cluster = kmeans.predict(scaled_data)[0]
                    
                    segment_labels = {
                        0: "High Value Customer",
                        1: "Loyal Customer",
                        2: "Occasional Shopper",
                        3: "At Risk Customer"
                    }
                    
                    segment_name = segment_labels.get(cluster, "Unknown Segment")
                    
                    # Display result matching the green box in the screenshot
                    st.markdown(f'<div class="cluster-badge">{cluster}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="segment-result">This customer belongs to: <strong>{segment_name}</strong></div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Prediction error: {e}")
            else:
                st.warning("Models not loaded. Please train them first.")

    elif st.session_state.current_page == "Recommendation":
        st.markdown('<div class="page-header">Product Recommender</div>', unsafe_allow_html=True)
        
        if product_names is not None:
            # Set default index to "GREEN VINTAGE SPOT BEAKER" if it exists in the list
            default_index = 0
            target_prod = "GREEN VINTAGE SPOT BEAKER"
            if target_prod in product_names:
                default_index = product_names.index(target_prod)
                
            selected_product = st.selectbox(
                "Enter Product Name",
                product_names,
                index=default_index
            )
            
            if st.button("Recommend"):
                if similarity_matrix is not None:
                    try:
                        idx = product_names.index(selected_product)
                        
                        # Get similarity scores and sort them (excluding self-similarity which is highest)
                        distances = list(enumerate(similarity_matrix[idx]))
                        distances = sorted(distances, reverse=True, key=lambda x: x[1])[1:6]
                        
                        st.markdown('<div style="font-weight: 500; font-size: 15px; color: #495057; margin-top: 15px; margin-bottom: 15px;">Recommended Products:</div>', unsafe_allow_html=True)
                        
                        for item in distances:
                            prod_name = product_names[item[0]]
                            st.markdown(f'<div class="rec-item">{prod_name}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Recommendation error: {e}")
                else:
                    st.warning("Similarity matrix not loaded.")
        else:
            st.warning("Product list not loaded. Please train the models.")