import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Set page config
st.set_page_config(
    page_title="Customer Conversion Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2E86C1;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .cluster-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .business-use-case {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border-left: 5px solid #4ECDC4;
    }
    .use-case-title {
        color: #2C3E50;
        font-size: 1.3rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .use-case-description {
        color: #34495E;
        font-size: 1rem;
        line-height: 1.6;
    }
    .benefit-card {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .roi-card {
        background: linear-gradient(135deg, #a8cc8c 0%, #6fba82 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_mappings():
    country_map = {
        1: "Australia", 2: "Austria", 3: "Belgium", 4: "British Virgin Islands", 5: "Cayman Islands",
        6: "Christmas Island", 7: "Croatia", 8: "Cyprus", 9: "Czech Republic", 10: "Denmark",
        11: "Estonia", 12: "unidentified", 13: "Faroe Islands", 14: "Finland", 15: "France",
        16: "Germany", 17: "Greece", 18: "Hungary", 19: "Iceland", 20: "India",
        21: "Ireland", 22: "Italy", 23: "Latvia", 24: "Lithuania", 25: "Luxembourg",
        26: "Mexico", 27: "Netherlands", 28: "Norway", 29: "Poland", 30: "Portugal",
        31: "Romania", 32: "Russia", 33: "San Marino", 34: "Slovakia", 35: "Slovenia",
        36: "Spain", 37: "Sweden", 38: "Switzerland", 39: "Ukraine", 40: "United Arab Emirates",
        41: "United Kingdom", 42: "USA", 43: "biz (.biz)", 44: "com (.com)", 45: "int (.int)",
        46: "net (.net)", 47: "org (*.org)"
    }
    colour_map = {
        1: "beige", 2: "black", 3: "blue", 4: "brown", 5: "burgundy", 6: "gray", 7: "green",
        8: "navy blue", 9: "of many colors", 10: "olive", 11: "pink", 12: "red", 13: "violet", 14: "white"
    }
    page1_map = {1: "trousers", 2: "skirts", 3: "blouses", 4: "sale"}
    location_map = {1: "top left", 2: "top middle", 3: "top right", 4: "bottom left", 5: "bottom middle", 6: "bottom right"}
    model_map = {1: "en face", 2: "profile"}
    price2_map = {1: "yes", 2: "no"}
    return country_map, colour_map, page1_map, location_map, model_map, price2_map

def engineer_features(df):
    """Convert click-level data to session-level features"""
    country_map, colour_map, page1_map, location_map, model_map, price2_map = load_mappings()
    
    if "country" in df.columns:
        df["country"] = df["country"].map(country_map).fillna(df["country"])
    if "colour" in df.columns:
        df["colour"] = df["colour"].map(colour_map).fillna(df["colour"])
    if "page1_main_category" in df.columns:
        df["page1_main_category"] = df["page1_main_category"].map(page1_map).fillna(df["page1_main_category"])
    if "location" in df.columns:
        df["location"] = df["location"].map(location_map).fillna(df["location"])
    if "model_photography" in df.columns:
        df["model_photography"] = df["model_photography"].map(model_map).fillna(df["model_photography"])
    if "price_2" in df.columns:
        df["price_2"] = df["price_2"].map(price2_map).fillna(df["price_2"])

    if "page2_clothing_model" not in df.columns:
        df["page2_clothing_model"] = np.nan

    session_features = df.groupby("session_id").agg(
        total_clicks=("order", "count"),
        unique_products_viewed=("page2_clothing_model", "nunique"),
        unique_categories=("page1_main_category", "nunique"),
        unique_colours=("colour", "nunique"),
        session_length=("order", "max"),
        avg_price=("price", "mean"),
        max_price=("price", "max"),
        min_price=("price", "min"),
        total_price_viewed=("price", "sum"),
        num_page_views=("page", "max"),
        price_high_ratio=("price_2", lambda x: (x == "yes").mean() if len(x) > 0 else 0),
        photo_profile_ratio=("model_photography", lambda x: (x == "profile").mean() if len(x) > 0 else 0),
        location_diversity=("location", "nunique")
    ).reset_index()

    bounce_features = df.groupby("session_id")["order"].count().reset_index(name="total_clicks_temp")
    bounce_features["is_bounce"] = (bounce_features["total_clicks_temp"] == 1).astype(int)
    bounce_features = bounce_features[["session_id", "is_bounce"]]

    exit_features = df.sort_values(["session_id", "order"]).groupby("session_id").tail(1)[["session_id", "page1_main_category"]].rename(columns={"page1_main_category": "exit_category"})

    revisit_features = df.groupby("session_id").agg(total_clicks_temp=("order", "count"), unique_products=("page2_clothing_model", "nunique")).reset_index()
    revisit_features["revisit_ratio"] = (revisit_features["total_clicks_temp"] - revisit_features["unique_products"]) / revisit_features["total_clicks_temp"].replace({0: 1})
    revisit_features = revisit_features[["session_id", "revisit_ratio"]]

    final_df = session_features.merge(bounce_features, on="session_id", how="left")
    final_df = final_df.merge(exit_features, on="session_id", how="left")
    final_df = final_df.merge(revisit_features, on="session_id", how="left")

    time_per_category = df.groupby(["session_id", "page1_main_category"]).size().unstack(fill_value=0).reset_index()
    new_cols = ["session_id"] + [f"time_on_{col}" for col in time_per_category.columns if col != "session_id"]
    time_per_category.columns = new_cols
    final_df = final_df.merge(time_per_category, on="session_id", how="left")

    first_category = df.sort_values(["session_id", "order"]).groupby("session_id").first()[["page1_main_category"]].rename(columns={"page1_main_category": "first_category"}).reset_index()
    last_category = df.sort_values(["session_id", "order"]).groupby("session_id").last()[["page1_main_category"]].rename(columns={"page1_main_category": "last_category"}).reset_index()
    final_df = final_df.merge(first_category, on="session_id", how="left")
    final_df = final_df.merge(last_category, on="session_id", how="left")

    time_on_cols = [c for c in final_df.columns if c.startswith("time_on_")]
    for col in time_on_cols:
        prop_col = "prop_" + col
        final_df[prop_col] = final_df[col].fillna(0) / final_df["total_clicks"].replace({0: 1})
    
    if "time_on_sale" in final_df.columns:
        final_df["prop_sale_clicks"] = final_df["time_on_sale"].fillna(0) / final_df["total_clicks"].replace({0: 1})
    else:
        final_df["prop_sale_clicks"] = 0.0

    if set(["year", "month", "day"]).issubset(df.columns):
        df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
        time_features = df.groupby("session_id")["date"].first().reset_index()
        time_features["month"] = time_features["date"].dt.month
        time_features["day"] = time_features["date"].dt.day
        time_features["day_of_week"] = time_features["date"].dt.dayofweek
        final_df = final_df.merge(time_features[["session_id", "month", "day", "day_of_week"]], on="session_id", how="left")
    else:
        final_df["month"] = 0
        final_df["day"] = 0
        final_df["day_of_week"] = 0

    return final_df

def load_models():
    """Load trained models"""
    try:
        model_class = joblib.load("xgboost_smote_model.pkl")
        best_threshold = joblib.load("xgboost_smote_best_threshold.pkl")
        feature_cols_class = joblib.load("feature_cols.pkl")
        model_reg = joblib.load("gradientboosting_regressor.pkl")
        feature_cols_reg = joblib.load("regression_feature_cols.pkl")
        st.success("✅ Models loaded successfully!")
        return model_class, best_threshold, feature_cols_class, model_reg, feature_cols_reg
    except FileNotFoundError as e:
        st.warning(f"⚠️ Model files not found. Using mock predictions for demonstration.")
        return None, None, None, None, None

def predict_conversion(features_df, model_class=None, best_threshold=None, feature_cols_class=None):
    """Classification prediction"""
    if model_class is None or best_threshold is None or feature_cols_class is None:
        predictions = np.random.choice([0, 1], size=len(features_df), p=[0.85, 0.15])
        return predictions
    
    try:
        feats = features_df.drop(columns=["session_id"])
        for c in ["exit_category", "first_category", "last_category"]:
            if c in feats.columns:
                feats = pd.get_dummies(feats, columns=[c], drop_first=True)
        for c in feats.select_dtypes(include=["bool"]).columns:
            feats[c] = feats[c].astype(int)
        X_class = feats.reindex(columns=feature_cols_class, fill_value=0)
        y_proba = model_class.predict_proba(X_class)[:, 1]
        y_pred = (y_proba >= best_threshold).astype(int)
        return y_pred
    except Exception as e:
        st.error(f"Error in classification: {str(e)}")
        predictions = np.random.choice([0, 1], size=len(features_df), p=[0.85, 0.15])
        return predictions

def predict_revenue(features_df, converted_mask, model_reg=None, feature_cols_reg=None):
    """Revenue prediction"""
    if model_reg is None or feature_cols_reg is None:
        n_converted = converted_mask.sum()
        revenue_pred = np.random.uniform(20, 50, size=n_converted)
        return revenue_pred
    
    try:
        feats = features_df.drop(columns=["session_id"])
        for c in ["exit_category", "first_category", "last_category"]:
            if c in feats.columns:
                feats = pd.get_dummies(feats, columns=[c], drop_first=True)
        for c in feats.select_dtypes(include=["bool"]).columns:
            feats[c] = feats[c].astype(int)
        X_reg = feats.loc[converted_mask].reindex(columns=feature_cols_reg, fill_value=0)
        y_reg = model_reg.predict(X_reg)
        return y_reg
    except Exception as e:
        st.error(f"Error in revenue prediction: {str(e)}")
        n_converted = converted_mask.sum()
        revenue_pred = np.random.uniform(20, 50, size=n_converted)
        return revenue_pred

def perform_clustering(features_df):
    """Perform customer segmentation clustering"""
    numeric_features = features_df.select_dtypes(include=[np.number]).fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(numeric_features)
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(X_pca)
    return clusters, X_pca, pca

def create_conversion_chart(predictions):
    """Create conversion prediction visualization"""
    conversion_counts = pd.Series(predictions).value_counts()
    fig = go.Figure(data=[
        go.Bar(
            x=['Will Not Convert', 'Will Convert'],
            y=[conversion_counts.get(0, 0), conversion_counts.get(1, 0)],
            marker_color=['#FF6B6B', '#4ECDC4'],
            text=[conversion_counts.get(0, 0), conversion_counts.get(1, 0)],
            textposition='auto',
        )
    ])
    fig.update_layout(title="Customer Conversion Predictions", xaxis_title="Prediction", yaxis_title="Number of Sessions", template="plotly_white", height=400)
    return fig

def create_revenue_chart(revenue_predictions):
    """Create revenue prediction visualization"""
    fig = go.Figure(data=[go.Histogram(x=revenue_predictions, nbinsx=20, marker_color='#45B7D1', opacity=0.7)])
    fig.update_layout(title="Predicted Revenue Distribution", xaxis_title="Predicted Revenue ($)", yaxis_title="Frequency", template="plotly_white", height=400)
    return fig

def create_cluster_visualization(features_df, clusters, X_pca):
    """Create cluster visualization"""
    fig = px.scatter(x=X_pca[:, 0], y=X_pca[:, 1], color=clusters.astype(str),
                     title="Customer Segments (PCA Visualization)",
                     labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'},
                     color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=500)
    return fig

def create_cluster_profiles(features_df, clusters):
    """Create cluster profile analysis"""
    df_with_clusters = features_df.copy()
    df_with_clusters['cluster'] = clusters
    
    # Exclude session_id from the analysis
    numeric_cols = df_with_clusters.select_dtypes(include=[np.number]).columns.tolist()
    if 'session_id' in numeric_cols:
        numeric_cols.remove('session_id')
    if 'cluster' in numeric_cols:
        numeric_cols.remove('cluster')
    
    cluster_profiles = df_with_clusters.groupby('cluster')[numeric_cols].mean()
    feature_importance = cluster_profiles.var().sort_values(ascending=False).head(8)
    top_features = feature_importance.index.tolist()
    
    fig = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, cluster in enumerate(cluster_profiles.index):
        fig.add_trace(go.Scatterpolar(
            r=cluster_profiles.loc[cluster, top_features].values,
            theta=top_features, fill='toself', name=f'Cluster {cluster}',
            line_color=colors[i % len(colors)]
        ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True)), title="Cluster Profiles", height=500)
    return fig

def create_churn_risk_chart(features_df):
    """Create churn risk visualization"""
    churn_indicators = features_df.copy()
    churn_indicators['churn_risk'] = 0
    churn_indicators.loc[churn_indicators['is_bounce'] == 1, 'churn_risk'] += 3
    churn_indicators.loc[churn_indicators['session_length'] <= 2, 'churn_risk'] += 2
    churn_indicators.loc[churn_indicators['total_clicks'] <= 3, 'churn_risk'] += 2
    churn_indicators.loc[churn_indicators['unique_products_viewed'] <= 1, 'churn_risk'] += 1
    churn_indicators['risk_level'] = pd.cut(churn_indicators['churn_risk'], bins=[-1, 1, 3, 5, 10], labels=['Low', 'Medium', 'High', 'Critical'])
    risk_counts = churn_indicators['risk_level'].value_counts()
    fig = px.pie(values=risk_counts.values, names=risk_counts.index, title="Churn Risk Distribution",
                 color_discrete_sequence=['#2ECC71', '#F39C12', '#E74C3C', '#8E44AD'])
    return fig, churn_indicators

def create_product_recommendation_analysis(df, features_df):
    """Analyze browsing patterns"""
    if 'page2_clothing_model' in df.columns and 'page1_main_category' in df.columns:
        category_transitions = []
        for session in df['session_id'].unique():
            session_data = df[df['session_id'] == session].sort_values('order')
            categories = session_data['page1_main_category'].tolist()
            for i in range(len(categories) - 1):
                category_transitions.append({'from_category': categories[i], 'to_category': categories[i + 1]})
        
        if category_transitions:
            transitions_df = pd.DataFrame(category_transitions)
            transition_matrix = pd.crosstab(transitions_df['from_category'], transitions_df['to_category'], normalize='index') * 100
            fig = px.imshow(transition_matrix, title="Category Transition Patterns",
                           labels=dict(x="Next Category", y="Current Category", color="Transition %"),
                           aspect="auto", color_continuous_scale="Blues")
            return fig, transition_matrix
    
    mock_data = np.random.rand(4, 4) * 100
    categories = ['trousers', 'skirts', 'blouses', 'sale']
    fig = px.imshow(mock_data, x=categories, y=categories, title="Category Transitions (Sample)",
                   labels=dict(x="Next", y="Current", color="%"), aspect="auto", color_continuous_scale="Blues")
    return fig, mock_data

def calculate_roi_metrics(predictions, revenue_predictions, features_df):
    """Calculate ROI metrics"""
    total_sessions = len(predictions)
    converted_sessions = predictions.sum()
    conversion_rate = converted_sessions / total_sessions if total_sessions > 0 else 0
    
    if len(revenue_predictions) > 0:
        avg_revenue_per_conversion = revenue_predictions.mean()
        total_predicted_revenue = revenue_predictions.sum()
    else:
        avg_revenue_per_conversion = 0
        total_predicted_revenue = 0
    
    estimated_marketing_cost_per_session = 5
    high_intent_sessions = converted_sessions * 2
    marketing_savings = max(0, (total_sessions - high_intent_sessions) * estimated_marketing_cost_per_session)
    
    baseline_conversion = 0.05
    predicted_lift = max(0, conversion_rate - baseline_conversion)
    revenue_lift = predicted_lift * total_sessions * avg_revenue_per_conversion
    
    return {
        'conversion_rate': conversion_rate,
        'total_predicted_revenue': total_predicted_revenue,
        'avg_revenue_per_conversion': avg_revenue_per_conversion,
        'marketing_savings': marketing_savings,
        'revenue_lift': revenue_lift,
        'total_sessions': total_sessions,
        'converted_sessions': converted_sessions
    }

def show_home_page():
    st.markdown('<h2 class="sub-header">Welcome to Customer Conversion Analytics</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><h3>🎯 Classification</h3><p>Predict customer conversion</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h3>💰 Regression</h3><p>Estimate revenue potential</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h3>👥 Clustering</h3><p>Segment customers</p></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🚀 How to Get Started")
    st.markdown("""
    1. Upload your trained model files (.pkl files)
    2. Upload your clickstream data (CSV format)
    3. Choose your analysis type from the sidebar
    4. Get predictions and insights
    5. Download results for further analysis
    """)

def show_predictions_page():
    st.markdown('<h2 class="sub-header">📈 Make Predictions</h2>', unsafe_allow_html=True)
    
    st.markdown("### 🤖 Model Files")
    model_files = st.file_uploader("Upload Model Files", type=['pkl'], accept_multiple_files=True, key="pred_model_files",
                                   help="Upload: xgboost_smote_model.pkl, xgboost_smote_best_threshold.pkl, feature_cols.pkl, gradientboosting_regressor.pkl, regression_feature_cols.pkl")
    
    if model_files:
        st.success(f"✅ {len(model_files)} model file(s) uploaded")
        for file in model_files:
            with open(file.name, 'wb') as f:
                f.write(file.getbuffer())
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload clickstream data (CSV)", type=['csv'], key="pred_csv_file")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Data loaded: {len(df)} rows")
            
            with st.spinner("🔄 Processing data..."):
                features_df = engineer_features(df)
                st.success(f"✅ Features engineered: {len(features_df)} sessions")
            
            with st.spinner("🔄 Loading models..."):
                model_class, best_threshold, feature_cols_class, model_reg, feature_cols_reg = load_models()
            
            st.markdown("---")
            tab1, tab2, tab3 = st.tabs(["🎯 Conversion", "💰 Revenue", "👥 Segmentation"])
            
            with tab1:
                st.markdown("### Customer Conversion Predictions")
                with st.spinner("🔄 Running classification..."):
                    predictions = predict_conversion(features_df, model_class, best_threshold, feature_cols_class)
                
                col1, col2, col3, col4 = st.columns(4)
                conversion_rate = predictions.mean()
                with col1:
                    st.metric("Conversion Rate", f"{conversion_rate:.1%}")
                with col2:
                    st.metric("Total Sessions", len(predictions))
                with col3:
                    st.metric("Converted", predictions.sum())
                with col4:
                    st.metric("Non-Converted", len(predictions) - predictions.sum())
                
                fig_conv = create_conversion_chart(predictions)
                st.plotly_chart(fig_conv, use_container_width=True)
                
                results_df = features_df[['session_id']].copy()
                results_df['predicted_conversion'] = predictions
                st.dataframe(results_df)
                
                csv_conv = results_df.to_csv(index=False)
                st.download_button("📥 Download Predictions", data=csv_conv, file_name="conversion_predictions.csv", mime="text/csv")
            
            with tab2:
                st.markdown("### Revenue Estimation")
                converted_mask = predictions == 1
                
                if converted_mask.sum() > 0:
                    with st.spinner("🔄 Running regression..."):
                        revenue_pred = predict_revenue(features_df, converted_mask, model_reg, feature_cols_reg)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Revenue", f"${revenue_pred.sum():,.2f}")
                    with col2:
                        st.metric("Avg Revenue", f"${revenue_pred.mean():.2f}")
                    with col3:
                        st.metric("Converted Sessions", converted_mask.sum())
                    with col4:
                        st.metric("Revenue/Session", f"${revenue_pred.sum()/len(features_df):.2f}")
                    
                    fig_rev = create_revenue_chart(revenue_pred)
                    st.plotly_chart(fig_rev, use_container_width=True)
                    
                    revenue_results = features_df.loc[converted_mask, ['session_id']].copy()
                    revenue_results['predicted_revenue'] = revenue_pred
                    st.dataframe(revenue_results)
                    
                    csv_rev = revenue_results.to_csv(index=False)
                    st.download_button("📥 Download Revenue", data=csv_rev, file_name="revenue_predictions.csv", mime="text/csv")
                else:
                    st.warning("⚠️ No sessions predicted to convert")
            
            with tab3:
                st.markdown("### Customer Segmentation")
                clusters, X_pca, pca = perform_clustering(features_df)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Clusters", len(np.unique(clusters)))
                with col2:
                    st.metric("Largest", max(np.bincount(clusters)))
                with col3:
                    st.metric("Smallest", min(np.bincount(clusters)))
                with col4:
                    st.metric("Balance", f"{min(np.bincount(clusters))/max(np.bincount(clusters)):.2f}")
                
                cluster_counts = pd.Series(clusters).value_counts().sort_index()
                fig_dist = px.pie(values=cluster_counts.values, names=[f"Cluster {i}" for i in cluster_counts.index], title="Segment Distribution")
                st.plotly_chart(fig_dist, use_container_width=True)
                
                fig_vis = create_cluster_visualization(features_df, clusters, X_pca)
                st.plotly_chart(fig_vis, use_container_width=True)
                
                fig_prof = create_cluster_profiles(features_df, clusters)
                st.plotly_chart(fig_prof, use_container_width=True)
                
                cluster_results = features_df[['session_id']].copy()
                cluster_results['cluster'] = clusters
                st.dataframe(cluster_results)
                
                csv_cluster = cluster_results.to_csv(index=False)
                st.download_button("📥 Download Clusters", data=csv_cluster, file_name="customer_clusters.csv", mime="text/csv")
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    else:
        st.info("👆 Please upload a CSV file to begin")

def show_business_use_cases():
    st.markdown('<h2 class="sub-header">🎯 Business Use Cases</h2>', unsafe_allow_html=True)
    st.markdown("Explore AI-powered customer analytics for e-commerce transformation.")
    
    st.markdown("### 🤖 Model Files (Optional)")
    model_files = st.file_uploader("Upload Model Files", type=['pkl'], accept_multiple_files=True, key="biz_model_files",
                                   help="Upload: xgboost_smote_model.pkl, xgboost_smote_best_threshold.pkl, feature_cols.pkl, gradientboosting_regressor.pkl, regression_feature_cols.pkl")
    
    if model_files:
        st.success(f"✅ {len(model_files)} model file(s) uploaded")
        for file in model_files:
            with open(file.name, 'wb') as f:
                f.write(file.getbuffer())
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload clickstream data (CSV)", type=['csv'], key="biz_csv_file", help="Upload CSV for business impact analysis")
    
    if uploaded_file is not None:
        try:
            with st.spinner("🔄 Loading and processing data..."):
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Data loaded: {len(df)} rows")
                features_df = engineer_features(df)
                st.success(f"✅ Features engineered: {len(features_df)} sessions")
            
            with st.spinner("🔄 Loading models and generating predictions..."):
                model_class, best_threshold, feature_cols_class, model_reg, feature_cols_reg = load_models()
                predictions = predict_conversion(features_df, model_class, best_threshold, feature_cols_class)
                converted_mask = predictions == 1
                
                if converted_mask.sum() > 0:
                    revenue_pred = predict_revenue(features_df, converted_mask, model_reg, feature_cols_reg)
                else:
                    revenue_pred = np.array([])
            
            roi_metrics = calculate_roi_metrics(predictions, revenue_pred, features_df)
            
            st.markdown("---")
            st.markdown('<h3 class="sub-header">📊 Business Impact Summary</h3>', unsafe_allow_html=True)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f'<div class="roi-card"><h4>Conversion Rate</h4><h2>{roi_metrics["conversion_rate"]:.1%}</h2><p>Predicted conversion</p></div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="roi-card"><h4>Revenue Potential</h4><h2>${roi_metrics["total_predicted_revenue"]:,.0f}</h2><p>From converted sessions</p></div>', unsafe_allow_html=True)
            with col3:
                st.markdown(f'<div class="roi-card"><h4>Marketing Savings</h4><h2>${roi_metrics["marketing_savings"]:,.0f}</h2><p>By targeting high-intent</p></div>', unsafe_allow_html=True)
            with col4:
                st.markdown(f'<div class="roi-card"><h4>Revenue Lift</h4><h2>${roi_metrics["revenue_lift"]:,.0f}</h2><p>From improved targeting</p></div>', unsafe_allow_html=True)
            
            st.markdown("---")
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Conversion", "💰 Revenue", "👥 Segmentation", "⚠️ Churn", "🛒 Recommendations"])
            
            with tab1:
                show_conversion_use_case(df, features_df, predictions, roi_metrics)
            with tab2:
                show_revenue_forecasting_use_case(df, features_df, predictions, revenue_pred, roi_metrics)
            with tab3:
                show_segmentation_use_case(df, features_df)
            with tab4:
                show_churn_reduction_use_case(df, features_df)
            with tab5:
                show_product_recommendation_use_case(df, features_df)
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.error(f"Details: {traceback.format_exc()}")
    else:
        st.info("👆 Upload CSV and model files to see real-time business impact analysis")
        show_static_business_use_cases()

def show_conversion_use_case(df, features_df, predictions, roi_metrics):
    st.markdown("### 🎯 Customer Conversion Prediction Analysis")
    st.markdown("**Objective:** Identify high-intent customers to optimize marketing spend")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📊 Conversion Insights")
        fig_conv = create_conversion_chart(predictions)
        st.plotly_chart(fig_conv, use_container_width=True)
    
    with col2:
        st.markdown("#### 🎯 Targeting Strategy")
        high_intent = (predictions == 1).sum()
        total = len(predictions)
        st.markdown(f"""
        **High-Intent Customers:** {high_intent:,} ({high_intent/total:.1%})
        
        **Actions:**
        - Target high-intent customers with premium ads
        - Offer personalized incentives to borderline customers
        - Create lookalike audiences
        - Implement dynamic pricing
        """)
    
    st.markdown("#### 💰 Business Impact")
    col1, col2, col3 = st.columns(3)
    baseline = 0.05
    lift = max(0, roi_metrics['conversion_rate'] - baseline)
    with col1:
        st.metric("Current Conversion", f"{roi_metrics['conversion_rate']:.1%}")
    with col2:
        st.metric("Conversion Lift", f"{lift:.1%}")
    with col3:
        st.metric("Marketing Savings", f"${roi_metrics['marketing_savings']:,.0f}")

def show_revenue_forecasting_use_case(df, features_df, predictions, revenue_pred, roi_metrics):
    st.markdown("### 💰 Revenue Forecasting Analysis")
    st.markdown("**Objective:** Predict customer spending to optimize pricing")
    
    if len(revenue_pred) > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 📈 Revenue Distribution")
            fig_rev = create_revenue_chart(revenue_pred)
            st.plotly_chart(fig_rev, use_container_width=True)
        
        with col2:
            st.markdown("#### 💡 Revenue Insights")
            st.markdown(f"""
            **Average Order Value:** ${revenue_pred.mean():.2f}
            **Total Revenue:** ${revenue_pred.sum():,.0f}
            
            **Strategies:**
            - Focus on high-value segments
            - Implement dynamic pricing
            - Optimize product mix
            - Create tiered loyalty programs
            """)
        
        st.markdown("#### 🎯 Revenue Scenarios")
        col1, col2, col3 = st.columns(3)
        total_rev = revenue_pred.sum()
        with col1:
            st.markdown(f'<div class="roi-card"><h4>Conservative (80%)</h4><h3>${total_rev*0.8:,.0f}</h3><p>Risk-adjusted</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="roi-card"><h4>Expected (100%)</h4><h3>${total_rev:,.0f}</h3><p>Model prediction</p></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="roi-card"><h4>Optimistic (120%)</h4><h3>${total_rev*1.2:,.0f}</h3><p>With optimization</p></div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ No converted sessions predicted")

def show_segmentation_use_case(df, features_df):
    st.markdown("### 👥 Customer Segmentation Analysis")
    st.markdown("**Objective:** Group customers for personalized marketing")
    
    clusters, X_pca, pca = perform_clustering(features_df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🎯 Customer Segments")
        fig_vis = create_cluster_visualization(features_df, clusters, X_pca)
        st.plotly_chart(fig_vis, use_container_width=True)
    
    with col2:
        st.markdown("#### 📊 Segment Characteristics")
        fig_prof = create_cluster_profiles(features_df, clusters)
        st.plotly_chart(fig_prof, use_container_width=True)
    
    st.markdown("#### 💡 Segment Strategies")
    cluster_counts = pd.Series(clusters).value_counts().sort_index()
    strategies = [
        {"name": "Browsers", "strategy": "Convert with targeted offers"},
        {"name": "Bargain Hunters", "strategy": "Highlight discounts"},
        {"name": "Premium Shoppers", "strategy": "Showcase premium products"},
        {"name": "Impulse Buyers", "strategy": "Create urgency"},
        {"name": "Researchers", "strategy": "Provide detailed info"}
    ]
    
    for i, (cid, count) in enumerate(cluster_counts.items()):
        if i < len(strategies):
            pct = count / len(clusters) * 100
            st.markdown(f'<div class="cluster-box"><h4>{strategies[i]["name"]} (Cluster {cid})</h4><p><strong>Size:</strong> {count:,} ({pct:.1f}%)</p><p><strong>Strategy:</strong> {strategies[i]["strategy"]}</p></div>', unsafe_allow_html=True)

def show_churn_reduction_use_case(df, features_df):
    st.markdown("### ⚠️ Churn Reduction Analysis")
    st.markdown("**Objective:** Identify at-risk customers for retention")
    
    fig_churn, churn_data = create_churn_risk_chart(features_df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🚨 Churn Risk Distribution")
        st.plotly_chart(fig_churn, use_container_width=True)
    
    with col2:
        st.markdown("#### 🛡️ Retention Strategies")
        risk_counts = churn_data['risk_level'].value_counts()
        total = len(churn_data)
        st.markdown(f"""
        **Risk Breakdown:**
        - **Critical:** {risk_counts.get('Critical', 0):,} ({risk_counts.get('Critical', 0)/total:.1%})
        - **High:** {risk_counts.get('High', 0):,} ({risk_counts.get('High', 0)/total:.1%})
        - **Medium:** {risk_counts.get('Medium', 0):,} ({risk_counts.get('Medium', 0)/total:.1%})
        - **Low:** {risk_counts.get('Low', 0):,} ({risk_counts.get('Low', 0)/total:.1%})
        """)
    
    st.markdown("#### 🎯 Prevention Strategies")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="business-use-case"><div class="use-case-title">🚨 Critical & High Risk</div><div class="use-case-description"><strong>Actions:</strong><ul><li>Send retention emails within 24h</li><li>Offer 10-20% discounts</li><li>Free shipping</li><li>Live chat support</li></ul></div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="business-use-case"><div class="use-case-title">⚠️ Medium Risk</div><div class="use-case-description"><strong>Actions:</strong><ul><li>Retarget with ads</li><li>Personalized recommendations</li><li>Loyalty program invite</li><li>Limited-time promotions</li></ul></div></div>', unsafe_allow_html=True)

def show_product_recommendation_use_case(df, features_df):
    st.markdown("### 🛒 Product Recommendation Analysis")
    st.markdown("**Objective:** Improve recommendations for cross-selling")
    
    fig_rec, trans_data = create_product_recommendation_analysis(df, features_df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🔄 Category Transitions")
        st.plotly_chart(fig_rec, use_container_width=True)
    
    with col2:
        st.markdown("#### 💡 Recommendation Insights")
        if isinstance(trans_data, pd.DataFrame):
            st.markdown("**Top Transitions:**")
            for i, (from_cat, row) in enumerate(trans_data.iterrows()):
                if i < 3:
                    to_cat = row.idxmax()
                    prob = row.max()
                    st.markdown(f"- {from_cat} → {to_cat}: {prob:.1f}%")
        
        st.markdown("""
        **Strategies:**
        - Implement collaborative filtering
        - Use transition patterns for cross-selling
        - Create product bundles
        - Personalize homepage
        - Optimize category placement
        """)
    
    st.markdown("#### 📈 Expected Impact")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="benefit-card"><h4>Cross-Selling Lift</h4><p><strong>25-35%</strong> increase in products/session</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="benefit-card"><h4>Average Order Value</h4><p><strong>15-25%</strong> increase</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="benefit-card"><h4>Satisfaction</h4><p><strong>30-40%</strong> improvement</p></div>', unsafe_allow_html=True)

def show_static_business_use_cases():
    st.markdown('<div class="business-use-case"><div class="use-case-title">🎯 1. Customer Conversion Prediction</div><div class="use-case-description"><strong>Challenge:</strong> Identifying high-intent visitors<br><br><strong>Solution:</strong> ML models analyze clickstream behavior<br><br><strong>Impact:</strong><ul><li>25-40% improvement in marketing ROI</li><li>15-25% reduction in acquisition costs</li></ul></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="business-use-case"><div class="use-case-title">💰 2. Revenue Forecasting</div><div class="use-case-description"><strong>Challenge:</strong> Predicting customer spending<br><br><strong>Solution:</strong> Regression models estimate potential spending<br><br><strong>Impact:</strong><ul><li>20-35% improvement in forecast accuracy</li><li>10-15% revenue increase</li></ul></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="business-use-case"><div class="use-case-title">👥 3. Customer Segmentation</div><div class="use-case-description"><strong>Challenge:</strong> Creating meaningful segments<br><br><strong>Solution:</strong> Clustering algorithms group customers<br><br><strong>Impact:</strong><ul><li>30-50% increase in campaign effectiveness</li><li>25-35% improvement in recommendations</li></ul></div></div>', unsafe_allow_html=True)

def show_about_page():
    st.markdown('<h2 class="sub-header">ℹ️ About This Application</h2>', unsafe_allow_html=True)
    st.markdown("""
    ### 🎯 Purpose
    This application analyzes customer clickstream data for business insights:
    
    1. **Customer Conversion Prediction** - Identify likely purchasers
    2. **Revenue Estimation** - Predict customer spending  
    3. **Customer Segmentation** - Group customers for targeted marketing
    4. **Business Use Cases** - Demonstrate ROI impact
    
    ### 🛠 Technology Stack
    - **Frontend**: Streamlit with custom CSS
    - **Backend**: Python with scikit-learn, pandas, numpy
    - **Visualization**: Plotly
    - **ML**: XGBoost, Gradient Boosting, K-means
    
    ### 📊 Features
    - Interactive file upload
    - Real-time predictions
    - Customer segmentation
    - Business use case analysis
    - ROI calculations
    - Downloadable results
    """)

def main():
    st.markdown('<h1 class="main-header">🛒 Customer Conversion Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Predict customer behavior, estimate revenue, and segment customers using AI</p>', unsafe_allow_html=True)

    st.sidebar.markdown("## 📊 Navigation")
    app_mode = st.sidebar.selectbox("Choose Analysis Type:", ["🏠 Home", "📈 Predictions", "🎯 Business Use Cases", "ℹ️ About"])

    if app_mode == "🏠 Home":
        show_home_page()
    elif app_mode == "📈 Predictions":
        show_predictions_page()
    elif app_mode == "🎯 Business Use Cases":
        show_business_use_cases()
    elif app_mode == "ℹ️ About":
        show_about_page()

if __name__ == "__main__":
    main()