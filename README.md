# CLIP Demo

This repository contains a streamlit application that demonstrates how to use OpenAI's CLIP model for a variety of natural language and computer vision tasks such as zero-shot classification, image clustering, text clustering, and semantic search.

Deployed App: https://openai-clip-utilities.streamlit.app/

---

## Installation
Clone this repository 

`git clone https://github.com/kitsamho/clip_app`

Use Python 3.12 and uv to install the locked dependencies:

```sh
uv sync --locked --python 3.12
```

---

## Use

Navigate to the cloned directory and launch the Streamlit app with 

`uv run --locked streamlit run clip_app.py`

Use the sidebar navigation menu to choose the task that you would like to explore.

For a Streamlit Community Cloud deployment, select Python 3.12 in Advanced settings
and set `clip_app.py` as the entrypoint. The lockfile selects CPU PyTorch on Linux.

---

## App Overview

This demo application provides several different sub-apps that allow you to explore the capabilities of OpenAI's CLIP model. 
These sub-apps include:

### Zero Shot Image Classification
The app shows a random Unsplash image and uses CLIP to score the labels you enter.
When Unsplash is unavailable, it uses an image from the bundled Rock Archive collection.

<img src="assets/image_classification.png" alt="Alternate Text" width="800"/>

### Zero Shot Text Classification - BBC Headlines

This app performs text classification on news headlines scraped from the BBC news website. 
It uses the OpenAI CLIP model to classify the headlines into user-specified labels. The app displays a random 
headline from a category selected by the user, and the user can input labels for the headline. The app then uses 
CLIP to classify the headline into those labels, and displays the predicted probabilities for each label. 
The user can then request a new headline to classify. 

<img src="assets/text_classification.png" alt="Alternate Text" width="800"/>

### Image Clustering

The app uses CLIP to generate image embeddings and the UMAP algorithm for 
dimensionality reduction to visualize the clustering of images. The user can input a URL to an image 
and the app will calculate its embedding and include it in the clustering. The resulting clusters are displayed as 
a scatter plot where each point represents an image, and similar images are grouped together.

<img src="assets/image_clustering.png" alt="Alternate Text" width="800"/>

### Text Clustering

This app is a text clustering tool that allows the user to input a short caption and see it visualized 
alongside a fixed sample of text embeddings. The app fits a UMAP projection on the first visit to this page after startup.
It projects each new caption into the same 2D space and highlights it in the Plotly chart.

<img src="assets/text_clustering.png" alt="Alternate Text" width="800"/>

### Semantic Search

This Streamlit app allows the user to perform semantic search of images using natural language queries. 
It uses the CLIP (Contrastive Language-Image Pre-Training) model to encode both the images and the natural 
language queries into embeddings, and then uses cosine similarity to rank the similarity between the query and a 
list of cached image embeddings. The app allows the user to input a natural language query and displays a grid of 
images that are most similar to the query, based on their embeddings.

<img src="assets/semantic_search.png" alt="Alternate Text" width="800"/>

## Cached Data
Note that some of these sub-apps require pre-cached embeddings of the relevant data. These are available in the /data directory of this repository.

### Images

Around 1250 images were scraped from https://www.rockarchive.com/ and their CLIP embeddings were generated locally. 
The resulting embeddings were then persisted to a Pandas DataFrame and cached locally for future use.

### Captions

To create captions for the images, https://ai.google.com/research/ConceptualCaptions/ was used. The captions' CLIP 
embeddings were also generated locally and pickled in a Pandas DataFrame, which was then cached locally.
