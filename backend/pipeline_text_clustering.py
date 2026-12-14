import numpy as np
import pandas as pd
import streamlit as st
from umap.umap_ import UMAP

from backend.clip_functions import calculate_text_features
from backend.show import plot_caption_clusters


@st.cache_resource
def load_caption_projection():
    captions = pd.read_pickle("data/embeddings/text_clustering_embeds_ccaptioning.pickle")
    sample = captions.sample(n=1500, random_state=42).reset_index(drop=True)
    reducer = UMAP(random_state=42, n_jobs=1, low_memory=True)
    coordinates = reducer.fit_transform(np.stack(sample["embed"].to_numpy()))
    reference = sample[["caption", "category"]].assign(
        x=coordinates[:, 0], y=coordinates[:, 1], size=1, text=""
    )
    return reducer, reference


def text_clustering_loop(tokenizer, model):
    user_input = st.text_input(
        "Write a short caption related to some of these domains",
        "birds flying in the sky",
    )
    reducer, reference = load_caption_projection()
    embedding = calculate_text_features([user_input], tokenizer, model, normalise=False)
    x, y = reducer.transform(embedding.detach().numpy())[0]
    user_point = pd.DataFrame({
        "caption": [user_input],
        "category": ["user"],
        "x": [x],
        "y": [y],
        "size": [5],
        "text": [user_input],
    })
    plot_data = pd.concat([reference, user_point], ignore_index=True)
    fig = plot_caption_clusters(
        plot_data, x="x", y="y", hover_data=["category", "caption"],
        color="category", size="size", opacity=0.3, text="text",
    )
    st.plotly_chart(fig)
