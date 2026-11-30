"""STEP 6 - GUI (Streamlit).  Run:  streamlit run app.py   [Person C]

Project requirements: user ID input, a button, top-5 results with content info, a message for invalid input.
"""
import joblib
import streamlit as st
import config

st.set_page_config(page_title="Yelp Recommender", layout="centered")
st.title("Yelp Content-Based Restaurant Recommender")


@st.cache_resource
def load_model():
    return joblib.load(config.MODEL_DIR / "recommender.joblib")


model = load_model()
sample_users = model.train.user_id.drop_duplicates().head(5).tolist()
st.caption("Example user IDs: " + ", ".join(sample_users))

user_id = st.text_input("User ID").strip()
if st.button("Get Recommendations"):
    if not user_id:
        st.warning("Please enter a User ID.")
    else:
        try:
            recs = model.recommend(user_id)
            st.success(f"Top {len(recs)} recommendations for {user_id}:")
            for i, r in recs.iterrows():
                st.markdown(f"**{i+1}. {r['name']}**  ({r['city']}, ⭐ {r['stars']})")
                st.write(f"Categories: {r['categories']}  |  Similarity: {r['similarity']:.3f}")
        except ValueError as e:
            st.error(str(e))
