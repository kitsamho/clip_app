import pickle
import yaml
import streamlit as st
import random


@st.cache_data
def load_yaml(filename):

    with open('backend/'+filename, 'r') as config_file:
        yml_file = yaml.load(config_file, Loader=yaml.FullLoader)
    return yml_file


@st.cache_data
def load_rockarchive_embeddings():
    import pandas as pd

    return pd.read_pickle("data/embeddings/image_clustering_embeds_rockarchive.pickle")

def get_random_element(_list):
    return random.choice(_list)

def load_pickle(filename):
    """Load a pickle file and return its contents as a dictionary"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data









