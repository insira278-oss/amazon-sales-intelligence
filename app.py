import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Amazon Sales & Discount Intelligence",
    page_icon="📊",
    layout="wide"
)

# 2. LOAD & CLEAN DATA (Cached for fast performance)
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("amazon.csv")
    df_clean = df.drop_duplicates(subset=["product_id"], keep="first").copy()

    # Clean currency & percentage strings
    df_clean["discounted_price"] = (
        df_clean["discounted_price"].str.replace("₹", "").str.replace(",", "").astype(float)
    )
    df_clean["actual_price"] = (
        df_clean["actual_price"].str.replace("₹", "").str.replace(",", "").astype(float)
    )
    df_clean["discount_percentage"] = (
        df_clean["discount_percentage"].str.replace("%", "").astype(float)
    )

    # Clean rating & rating_count
    df_clean["rating"] = pd.to_numeric(df_clean["rating"], errors="coerce")
    df_clean["rating_count"] = pd.to_numeric(
        df_clean["rating_count"].astype(str).str.replace(",", ""), errors="coerce"
    )
    df_clean = df_clean.dropna(subset=["rating", "rating_count"]).copy()

    # Feature Engineering
    df_clean["main_category"] = df_clean["category"].apply(lambda x: x.split("|")[0])
    df_clean["sub_category"] = df_clean["category"].apply(lambda x: x.split("|")[-1])
    df_clean["price_tier"] = pd.cut(
        df_clean["discounted_price"],
        bins=[0, 500, 2000, 10000, 100000],
        labels=["Budget (<₹500)", "Mid-Range (₹500-2k)", "Upper-Mid (₹2k-10k)", "Premium (>₹10k)"],
    )
    return df_clean

df = load_and_clean_data()

# 3. SIDEBAR FILTERS
st.sidebar.header("🔍 Filter Dashboard")
categories = sorted(df["main_category"].unique())
selected_cats = st.sidebar.multiselect(
    "Select Product Categories:",
    options=categories,
    default=["Electronics", "Computers&Accessories", "Home&Kitchen", "OfficeProducts"],
)

min_disc, max_disc = st.sidebar.slider(
    "Discount Percentage Range (%):",
    min_value=0,
    max_value=100,
    value=(0, 100),
)

# Apply filters
filtered_df = df[
    (df["main_category"].isin(selected_cats))
    & (df["discount_percentage"] >= min_disc)
    & (df["discount_percentage"] <= max_disc)
]

# 4. HEADER & EXECUTIVE KPI CARDS
st.title("📊 Amazon India: Discount & Category Intelligence Dashboard")
st.markdown(
    "Interactive analysis of **1,348 unique Amazon products** evaluating how discount depth, "
    "price tiers, and product categories impact customer ratings and review engagement."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Unique Products", f"{len(filtered_df):,}")
col2.metric("Average Rating", f"{filtered_df['rating'].mean():.2f} ★")
col3.metric("Median Discount", f"{filtered_df['discount_percentage'].median():.0f}%")
col4.metric("Total Customer Reviews", f"{filtered_df['rating_count'].sum() / 1e6:.2f}M")

st.divider()

# 5. BUSINESS QUESTION 1: DISCOUNT IMPACT
st.subheader("1️⃣ Business Question 1: Do Steep Discounts Drive Higher Ratings or Volume?")
q1_col1, q1_col2 = st.columns(2)

with q1_col1:
    fig_scatter = px.scatter(
        filtered_df,
        x="discount_percentage",
        y="rating",
        color="main_category",
        hover_data=["product_name", "discounted_price", "rating_count"],
        opacity=0.6,
        title="Discount % vs. Customer Rating (Weak Negative Correlation: r = -0.16)",
        labels={"discount_percentage": "Discount (%)", "rating": "Rating (1–5)"},
    )
    fig_scatter.update_layout(height=420)
    st.plotly_chart(fig_scatter, use_container_width=True)

with q1_col2:
    fig_box = px.box(
        filtered_df,
        x="main_category",
        y="discount_percentage",
        color="main_category",
        title="Discount Strategy Distribution by Category",
        labels={"main_category": "Category", "discount_percentage": "Discount (%)"},
    )
    fig_box.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig_box, use_container_width=True)

st.info(
    "**Key Takeaway (Q1):** Steep discounts (>70%) do **not** improve ratings ($r = -0.16$) or review volume ($r = 0.003$). "
    "Capping promotional discounts around **40%–50%** protects profit margins without sacrificing customer satisfaction."
)

st.divider()

# 6. BUSINESS QUESTION 2: CATEGORY & PRICE TIER PERFORMANCE
st.subheader("2️⃣ Business Question 2: Which Categories & Price Tiers Lead Engagement?")
q2_col1, q2_col2 = st.columns(2)

with q2_col1:
    cat_perf = (
        filtered_df.groupby("main_category", as_index=False)
        .agg(total_reviews=("rating_count", "sum"), avg_rating=("rating", "mean"))
        .sort_values("total_reviews", ascending=False)
    )
    fig_cat = px.bar(
        cat_perf,
        x="main_category",
        y="total_reviews",
        color="avg_rating",
        color_continuous_scale="Tealgrn",
        title="Total Review Volume & Avg Rating by Category",
        labels={"main_category": "Category", "total_reviews": "Total Reviews", "avg_rating": "Avg Rating"},
    )
    fig_cat.update_layout(height=420)
    st.plotly_chart(fig_cat, use_container_width=True)

with q2_col2:
    tier_perf = (
        filtered_df.groupby("price_tier", observed=False, as_index=False)
        .agg(median_reviews=("rating_count", "median"), avg_rating=("rating", "mean"))
    )
    fig_tier = px.bar(
        tier_perf,
        x="price_tier",
        y="median_reviews",
        text=tier_perf["avg_rating"].apply(lambda x: f"{x:.2f} ★"),
        title="Median Engagement Volume & Rating by Price Tier",
        labels={"price_tier": "Price Tier", "median_reviews": "Median Reviews per Product"},
    )
    fig_tier.update_traces(marker_color="#3b7ea1", textposition="outside")
    fig_tier.update_layout(height=420)
    st.plotly_chart(fig_tier, use_container_width=True)

# Chart 5: Top 10 Sub-Categories
top_sub = (
    filtered_df.groupby("sub_category", as_index=False)
    .agg(total_reviews=("rating_count", "sum"), avg_rating=("rating", "mean"))
    .sort_values("total_reviews", ascending=True)
    .tail(10)
)
fig_sub = px.bar(
    top_sub,
    x="total_reviews",
    y="sub_category",
    orientation="h",
    color="avg_rating",
    color_continuous_scale="Blues",
    title="Top 10 Sub-Categories Driving Customer Review Volume",
    labels={"total_reviews": "Total Reviews", "sub_category": "Sub-Category", "avg_rating": "Avg Rating"},
)
fig_sub.update_layout(height=450)
st.plotly_chart(fig_sub, use_container_width=True)

# 7. RAW DATA PREVIEW
with st.expander("📄 View Cleaned Dataset Table"):
    st.dataframe(
        filtered_df[
            ["product_name", "main_category", "discounted_price", "discount_percentage", "rating", "rating_count"]
        ].head(50),
        use_container_width=True,
    )
