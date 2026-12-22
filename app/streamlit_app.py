import os, requests, streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.title("🏡 King County House Price Estimator")

c1, c2 = st.columns(2)
bed = c1.number_input("Bedrooms", 0, 15, 3)
bath = c2.number_input("Bathrooms", 0.0, 10.0, 2.0, 0.25)
sqft = c1.number_input("Living area (sqft)", 200, 15000, 1800)
grade = c2.slider("Grade (build quality)", 1, 13, 7)
yr = c1.number_input("Year built", 1900, 2030, 1975)
water = c2.checkbox("Waterfront")
zipc = st.selectbox("Zipcode", requests.get(f"{API}/zipcodes").json())

if st.button("Estimate price"):
    r = requests.post(f"{API}/predict", json={
        "bedrooms": bed, "bathrooms": bath, "sqft_living": sqft,
        "sqft_above": sqft, "grade": grade, "yr_built": yr,
        "waterfront": int(water), "zipcode": zipc})
    st.success(f"Estimated price: ${r.json()['predicted_price_usd']:,.0f}")