import streamlit as st


def main():
    st.set_page_config(layout="wide")
    st.sidebar.image("assets/OpenAI_Logo.png", width=300)
    st.sidebar.title("CLIP Demo")

    selection = st.sidebar.radio("Go to", [
        "Zero Shot Image Classification",
        "Zero Shot Text Classification",
        "Text Clustering",
        "Semantic Search",
        "Appendix",
    ])
    if selection == "Appendix":
        from backend.app_pages import data

        data.write()
        return

    from backend.clip_functions import download_clip_model
    from backend.load import load_yaml

    config = load_yaml("config.yaml")
    model, processor, tokenizer = download_clip_model(
        config["CLIP_MODEL"][0], revision=config["CLIP_MODEL_REVISION"]
    )

    if selection == "Zero Shot Image Classification":
        from backend.app_pages import image_classification

        image_classification.write(processor, model, tokenizer)
    elif selection == "Zero Shot Text Classification":
        from backend.app_pages import text_classification

        text_classification.write(tokenizer, model)
    elif selection == "Text Clustering":
        from backend.app_pages import text_clustering

        text_clustering.write(tokenizer, model)
    elif selection == "Semantic Search":
        from backend.app_pages import semantic_search
        from backend.load import load_rockarchive_embeddings

        semantic_search.write(load_rockarchive_embeddings(), model, tokenizer)


if __name__ == "__main__":
    main()
