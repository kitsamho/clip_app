import requests
from bs4 import BeautifulSoup


def get_response(prefix, suffix):
    url = prefix+suffix
    response = requests.get(url, timeout=5)
    return response

def get_soup(category):
    soup = BeautifulSoup(category.text, 'html.parser')
    return soup


def get_unsplash_urls_from_soup(soup):
    unsplash_urls = []
    for img in soup.find_all('img'):
        try:
            img_url = img['src']
            if 'https://images.unsplash.com/photo' in img_url:
                unsplash_urls.append(img_url)
        except:
            pass
    return unsplash_urls


def scrape_unsplash_urls(prefix, categories):
    images_scraped = []
    for category in categories:
        try:
            response = get_response(prefix, category)
        except requests.RequestException:
            break
        if response.status_code in (401, 403, 429):
            break
        if response.ok:
            images_scraped.extend(get_unsplash_urls_from_soup(get_soup(response)))
    return images_scraped

def get_bbc_headlines_from_soup(soup):
    bbc_headlines = []
    # Find all the headlines using the "h3" tag and "gs-c-promo-heading" class
    headlines= soup.find_all("p")
    # Loop through each headline and print the text
    for headline in headlines:
        try:
            bbc_headlines.append(headline.get_text())
        except:
            pass
    return [i for i in bbc_headlines if len(i.split()) >=7]

def scrape_bbc_headlines(prefix, categories: list):
    headlines = []
    for category in categories:
        try:
            response = get_response(prefix, category)
        except requests.RequestException:
            continue
        if response.ok:
            headlines.extend(get_bbc_headlines_from_soup(get_soup(response)))
    return headlines


