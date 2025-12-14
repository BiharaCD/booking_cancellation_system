import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Custom CSS for better styling
st.set_page_config(
    page_title="Hotel Cancellation Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #3498db;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 2rem 0;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-canceled {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .prediction-not-canceled {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
    .info-box {
        background: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load your trained model and scaler
@st.cache_resource
def load_model():
    try:
        model = joblib.load('hotel_cancellation_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

model, scaler = load_model()

# Header
st.markdown('<h1 class="main-header">🏨 Hotel Booking Cancellation Predictor</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.markdown("### 📊 Model Information")
    if scaler:
        try:
            expected_features = list(scaler.feature_names_in_)
            st.metric("Features", len(expected_features))
        except AttributeError:
            st.error("Could not get feature names from scaler.")
            expected_features = None
    else:
        expected_features = None
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    This tool predicts the likelihood of a hotel booking cancellation based on booking details.
    
    Fill in the form and click **Predict** to get instant results.
    """)

if model and scaler and expected_features:
    # Main form container
    with st.container():
        st.markdown('<div class="sub-header">📝 Enter Booking Details</div>', unsafe_allow_html=True)
        
        # Guest Information Section
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            st.markdown("#### 👥 Guest Information")
            st.markdown('<div class="info-box">Tell us about the guests</div>', unsafe_allow_html=True)
            
            adults = st.number_input(
                "👤 Number of adults",
                min_value=1,
                max_value=10,
                value=2,
                help="Number of adult guests"
            )
            children = st.number_input(
                "👶 Number of children",
                min_value=0,
                max_value=5,
                value=0,
                help="Number of children"
            )
            is_repeated_guest = st.selectbox(
                "🔄 Repeated guest",
                options=[("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0],
                help="Is this a returning guest?"
            )[1]
            previous_cancellations = st.number_input(
                "❌ Previous cancellations",
                min_value=0,
                value=0,
                help="Number of previous cancellations"
            )
            previous_bookings_not_canceled = st.number_input(
                "✅ Previous successful bookings",
                min_value=0,
                value=0,
                help="Number of previous bookings that were not canceled"
            )
        
        with col2:
            st.markdown("#### 📅 Booking Details")
            st.markdown('<div class="info-box">Booking timing and duration</div>', unsafe_allow_html=True)
            
            lead_time = st.number_input(
                "⏰ Lead time (days)",
                min_value=0,
                value=30,
                help="Days between booking and arrival"
            )
            arrival_date_month = st.selectbox(
                "📆 Arrival month",
                ['January', 'February', 'March', 'April', 'May', 'June',
                 'July', 'August', 'September', 'October', 'November', 'December'],
                index=6,
                help="Month of arrival"
            )
            stays_in_weekend_nights = st.number_input(
                "🌙 Weekend nights",
                min_value=0,
                value=0,
                help="Number of weekend nights"
            )
            stays_in_week_nights = st.number_input(
                "🌆 Week nights",
                min_value=0,
                value=2,
                help="Number of week nights"
            )
        
        st.markdown("---")
        
        # Room & Pricing Section
        col3, col4 = st.columns(2, gap="large")
        
        with col3:
            st.markdown("#### 🛏️ Room & Pricing")
            st.markdown('<div class="info-box">Room details and pricing</div>', unsafe_allow_html=True)
            
            adr = st.number_input(
                "💰 ADR (Average Daily Rate)",
                min_value=0.0,
                value=75.0,
                step=0.01,
                format="%.2f",
                help="Average daily rate in local currency"
            )
            reserved_room_type = st.selectbox(
                "🔑 Reserved room type",
                ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L'],
                index=0,
                help="Room type reserved by customer"
            )
            assigned_room_type = st.selectbox(
                "🏠 Assigned room type",
                ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'P'],
                index=0,
                help="Room type assigned to customer"
            )
            total_of_special_requests = st.number_input(
                "⭐ Special requests",
                min_value=0,
                value=0,
                help="Number of special requests"
            )
        
        with col4:
            st.markdown("#### ⚙️ Booking Preferences")
            st.markdown('<div class="info-box">Booking channel and preferences</div>', unsafe_allow_html=True)
            
            hotel = st.selectbox(
                "🏨 Hotel type",
                ['Resort Hotel', 'City Hotel'],
                index=0,
                help="Type of hotel"
            )
            meal = st.selectbox(
                "🍽️ Meal type",
                ['BB', 'HB', 'FB', 'SC', 'Undefined'],
                index=0,
                help="BB = Bed & Breakfast, HB = Half Board, FB = Full Board, SC = Self Catering"
            )
            market_segment = st.selectbox(
                "📈 Market segment",
                ['Direct', 'Corporate', 'Online TA', 'Offline TA/TO', 'Complementary', 'Groups', 'Undefined', 'Aviation'],
                index=0,
                help="Market segment designation"
            )
            distribution_channel = st.selectbox(
                "🌐 Distribution channel",
                ['Direct', 'Corporate', 'TA/TO', 'Undefined', 'GDS'],
                index=0,
                help="Booking distribution channel"
            )
            deposit_type = st.selectbox(
                "💳 Deposit type",
                ['No Deposit', 'Non Refund', 'Refundable'],
                index=0,
                help="Type of deposit made"
            )
            customer_type = st.selectbox(
                "👤 Customer type",
                ['Transient', 'Transient-Party', 'Contract', 'Group'],
                index=0,
                help="Type of customer"
            )
        
        # Set defaults for less important features
        babies = 0
        arrival_date_year = 2024
        arrival_date_week_number = 30
        arrival_date_day_of_month = 15
        booking_changes = 0
        days_in_waiting_list = 0
        agent = 0
        company = 0
        required_car_parking_spaces = 0
        country = "PRT"
        city = "Chandigarh"
        
        st.markdown("---")
        
        # Prediction Button
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            predict_button = st.button("🔮 Predict Cancellation", use_container_width=True)
        
        # Create a base DataFrame with all raw features
        input_dict = {
            'hotel': hotel,
            'lead_time': lead_time,
            'arrival_date_year': arrival_date_year,
            'arrival_date_month': arrival_date_month,
            'arrival_date_week_number': arrival_date_week_number,
            'arrival_date_day_of_month': arrival_date_day_of_month,
            'stays_in_weekend_nights': stays_in_weekend_nights,
            'stays_in_week_nights': stays_in_week_nights,
            'adults': adults,
            'children': children,
            'babies': babies,
            'meal': meal,
            'country': country,
            'market_segment': market_segment,
            'distribution_channel': distribution_channel,
            'is_repeated_guest': is_repeated_guest,
            'previous_cancellations': previous_cancellations,
            'previous_bookings_not_canceled': previous_bookings_not_canceled,
            'reserved_room_type': reserved_room_type,
            'assigned_room_type': assigned_room_type,
            'booking_changes': booking_changes,
            'deposit_type': deposit_type,
            'agent': agent if agent > 0 else np.nan,
            'company': company if company > 0 else np.nan,
            'days_in_waiting_list': days_in_waiting_list,
            'customer_type': customer_type,
            'adr': adr,
            'required_car_parking_spaces': required_car_parking_spaces,
            'total_of_special_requests': total_of_special_requests,
            'city': city
        }
        
        # Create DataFrame
        input_df = pd.DataFrame([input_dict])
        
        # One-hot encode categorical features
        categorical_cols = ['arrival_date_month', 'meal', 'deposit_type', 'customer_type', 
                           'market_segment', 'distribution_channel', 'hotel', 'reserved_room_type', 
                           'assigned_room_type', 'country', 'city']
        
        for col in categorical_cols:
            if col in input_df.columns:
                dummies = pd.get_dummies(input_df[col], prefix=col)
                input_df = pd.concat([input_df.drop([col], axis=1), dummies], axis=1)
        
        # Create a DataFrame with all expected features, initialized to 0
        feature_dict = {feature: 0 for feature in expected_features}
        input_data = pd.DataFrame([feature_dict])
        
        # Map our input values to the expected features
        numeric_mappings = {
            'lead_time': 'lead_time',
            'arrival_date_year': 'arrival_date_year',
            'arrival_date_week_number': 'arrival_date_week_number',
            'arrival_date_day_of_month': 'arrival_date_day_of_month',
            'stays_in_weekend_nights': 'stays_in_weekend_nights',
            'stays_in_week_nights': 'stays_in_week_nights',
            'adults': 'adults',
            'children': 'children',
            'babies': 'babies',
            'is_repeated_guest': 'is_repeated_guest',
            'previous_cancellations': 'previous_cancellations',
            'previous_bookings_not_canceled': 'previous_bookings_not_canceled',
            'booking_changes': 'booking_changes',
            'days_in_waiting_list': 'days_in_waiting_list',
            'adr': 'adr',
            'required_car_parking_spaces': 'required_car_parking_spaces',
            'total_of_special_requests': 'total_of_special_requests',
        }
        
        for key, feature_name in numeric_mappings.items():
            if feature_name in expected_features and key in input_dict:
                input_data[feature_name] = input_dict[key]
        
        # Handle one-hot encoded features
        for feature in expected_features:
            if feature in input_df.columns:
                input_data[feature] = input_df[feature].iloc[0]
            elif feature.startswith('arrival_date_month_'):
                month_name = feature.replace('arrival_date_month_', '').lower()
                month_map = {
                    'january': 'January', 'february': 'February', 'march': 'March',
                    'april': 'April', 'may': 'May', 'june': 'June',
                    'july': 'July', 'august': 'August', 'september': 'September',
                    'october': 'October', 'november': 'November', 'december': 'December'
                }
                if month_name in month_map and month_map[month_name] == arrival_date_month:
                    input_data[feature] = 1
            elif feature.startswith('meal_'):
                meal_val = feature.replace('meal_', '')
                if meal_val == meal:
                    input_data[feature] = 1
            elif feature.startswith('deposit_type_'):
                deposit_val = feature.replace('deposit_type_', '')
                if deposit_val == deposit_type.replace(' ', '_'):
                    input_data[feature] = 1
            elif feature.startswith('customer_type_'):
                customer_val = feature.replace('customer_type_', '')
                if customer_val == customer_type.replace('-', '_'):
                    input_data[feature] = 1
            elif feature.startswith('market_segment_'):
                segment_val = feature.replace('market_segment_', '')
                if segment_val == market_segment.replace(' ', '_'):
                    input_data[feature] = 1
            elif feature.startswith('distribution_channel_'):
                channel_val = feature.replace('distribution_channel_', '')
                if channel_val == distribution_channel.replace('/', '_'):
                    input_data[feature] = 1
            elif feature.startswith('hotel_'):
                hotel_val = feature.replace('hotel_', '')
                if hotel_val == hotel.replace(' ', '_'):
                    input_data[feature] = 1
            elif feature.startswith('reserved_room_type_'):
                room_val = feature.replace('reserved_room_type_', '')
                if room_val == reserved_room_type:
                    input_data[feature] = 1
            elif feature.startswith('assigned_room_type_'):
                room_val = feature.replace('assigned_room_type_', '')
                if room_val == assigned_room_type:
                    input_data[feature] = 1
            elif feature.startswith('country_'):
                country_val = feature.replace('country_', '')
                if country_val == country:
                    input_data[feature] = 1
            elif feature.startswith('city_'):
                city_val = feature.replace('city_', '')
                if city_val == city.replace(' ', '_'):
                    input_data[feature] = 1
        
        # Ensure columns are in the exact order expected by the scaler
        input_data = input_data[expected_features]
        
        # Handle NaN values
        input_data = input_data.fillna(0)
        
        # Scale numeric features and predict
        if predict_button:
            try:
                with st.spinner('🔄 Processing your booking details...'):
                    input_scaled = scaler.transform(input_data)
                    pred = model.predict(input_scaled)[0]
                    prob = model.predict_proba(input_scaled)[0][1]
                
                st.markdown("---")
                st.markdown('<div class="sub-header">📊 Prediction Results</div>', unsafe_allow_html=True)
                
                # Result display
                result_col1, result_col2 = st.columns(2, gap="large")
                
                with result_col1:
                    if pred == 1:
                        st.markdown(f"""
                        <div class="prediction-box prediction-canceled">
                            <h2 style="font-size: 2.5rem; margin: 0;">⚠️ Canceled</h2>
                            <p style="font-size: 1.2rem; margin-top: 1rem;">This booking is likely to be canceled</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="prediction-box prediction-not-canceled">
                            <h2 style="font-size: 2.5rem; margin: 0;">✅ Not Canceled</h2>
                            <p style="font-size: 1.2rem; margin-top: 1rem;">This booking is likely to proceed</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with result_col2:
                    st.markdown("### 📈 Cancellation Probability")
                    # Progress bar
                    st.progress(prob)
                    st.metric("Probability", f"{prob:.1%}")
                    
                    # Risk level indicator
                    if prob < 0.3:
                        risk_level = "🟢 Low Risk"
                        risk_color = "#2ecc71"
                    elif prob < 0.6:
                        risk_level = "🟡 Medium Risk"
                        risk_color = "#f39c12"
                    else:
                        risk_level = "🔴 High Risk"
                        risk_color = "#e74c3c"
                    
                    st.markdown(f"""
                    <div style="padding: 1rem; background: #f8f9fa; border-radius: 8px; margin-top: 1rem;">
                        <h4 style="color: {risk_color}; margin: 0;">{risk_level}</h4>
                    </div>
                    """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                with st.expander("🔍 Debug Information"):
                    st.write("Expected features:", expected_features[:20], "...")
                    st.write("Available features in input:", list(input_data.columns)[:20], "...")
                    st.write("Missing features:", [f for f in expected_features if f not in input_data.columns][:20])
else:
    st.error("⚠️ Model files could not be loaded. Please check that 'hotel_cancellation_model.pkl' and 'scaler.pkl' are in the correct location.")