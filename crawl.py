"""Crawl service titles with their category and subcategory from a Kmong category listing (Selenium + Chrome).

The CSS class names and XPath below match the Kmong site at crawl time and may need updating if the site changes.
"""
import argparse
import os

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from tqdm import tqdm

LIST_URL = ("https://kmong.com/category/{category_id}?page={page}&sort=ranking_points&company=false&ratings="
            "&has_portfolio=false&is_contactable=false&is_prime=false&is_fast_reaction=false&meta=&min_price=0&max_price=0")
POPUP_CLOSE = "ab-close-button"
SERVICE_CARD = "css-mcjshf"
TITLE_XPATH = '//*[@id="__next"]/div/div/section[1]/div/div[1]/div/div[1]/h1'
CATEGORY_BOX = "css-j2at52"
COLUMNS = ["서비스명", "카테고리", "하위카테고리"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--category_id", type=int, default=6, help="number in kmong.com/category/<id> (6 = IT·프로그래밍)")
    p.add_argument("--max_page", type=int, default=327, help="last listing page of the category")
    p.add_argument("--output", default="data/kmong_crawled.csv")
    p.add_argument("--headless", action="store_true")
    return p.parse_args()


def make_driver(headless):
    options = Options()
    options.add_experimental_option("excludeSwitches", ["disable-popup-blocking", "enable-logging"])
    for arg in ["--disable-notifications", "--disable-extensions", "--no-sandbox", "--disable-infobars"]:
        options.add_argument(arg)
    if headless:
        options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)
    driver.implicitly_wait(3)
    return driver


def close_popup(driver):
    try:
        driver.find_element(By.CLASS_NAME, POPUP_CLOSE).click()
    except NoSuchElementException:
        pass


def scrape_service(driver):
    """[title, category, subcategory] of the service page in the current tab."""
    close_popup(driver)
    title = driver.find_element(By.XPATH, TITLE_XPATH).text
    p_tags = driver.find_element(By.CLASS_NAME, CATEGORY_BOX).find_elements(By.TAG_NAME, "p")
    return [title, p_tags[0].text, p_tags[1].text if len(p_tags) > 1 else "기타"]


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    driver = make_driver(args.headless)
    rows = []
    try:
        for page in tqdm(range(1, args.max_page + 1)):
            driver.get(LIST_URL.format(category_id=args.category_id, page=page))
            close_popup(driver)
            for card in driver.find_elements(By.CLASS_NAME, SERVICE_CARD):
                card.click()  # opens the service page in a new tab
                driver.switch_to.window(driver.window_handles[1])
                rows.append(scrape_service(driver))
                driver.close()
                driver.switch_to.window(driver.window_handles[0])
            pd.DataFrame(rows, columns=COLUMNS).to_csv(args.output, index=False)  # save after every page
    finally:
        driver.quit()
    print(f"{len(rows)} services saved to {args.output}")


if __name__ == "__main__":
    main()
