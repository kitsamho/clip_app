from backend.pipeline_image_classification import get_unsplash_images, image_classification_loop
from backend.load import load_rockarchive_embeddings
import streamlit as st
from backend.show import tech_summary_side_bar


def write(processor, model, tokeniser):
    tech_summary_side_bar('zero_shot_classification_imagery')
    st.title('Zero Shot Image Classification')
    st.markdown('#')
    st.markdown('#')
    image_urls = get_unsplash_images()
    if not image_urls:
        st.caption("Unsplash is unavailable. Showing Rock Archive images.")
        image_urls = load_rockarchive_embeddings()["url"].dropna().tolist()
    image_classification_loop(image_urls, processor, model, tokeniser)
    return























