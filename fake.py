import pickle
import streamlit as st

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

        st.title = ("Fake News Detector")
        st.divider()
        news = st.text_area("Please Enter your News")

        if st.button("predict"):
            if news.strip() == "":
                st.warning("Please enter a news")
            else:
                news_vec = vectorizer.transform([news])
                prediction = model.predict(news_vec)[0]

                proba = model.predict_proba(news_vec)[0]

                true = proba[1]
                false = proba[0]

                st.divider()

                if prediction == 1:
                    st.success("This news is true")
                else:
                    st.error("Don't beleive on everything")

                    # Metrics
        col1, col2 = st.columns(2)

        with col1:
            st.metric("True", f"{true:.2f}")

        with col2:
            st.metric("False", f"{false:.2f}")

        # Progress bar
        st.write("Confidence")
        st.progress(int(max(true, false) * 100))


st.sidebar.title("About")
st.sidebar.title("Made Using Machine Learning Concepts")
