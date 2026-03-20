import requests
import time
from bs4 import BeautifulSoup;

import pandas as pd

world_bank_data_frame = pd.read_csv("./data_sets/API_NY.GDP.MKTP.CD_DS2_en_csv_v2_133326.csv", skiprows=4)

# https://replit.com/discover/how-to-convert-string-to-title-case-in-python
# Needed a proper title case function since the names from globalewaste are all capitalized
# str.capitalize() capitalizes the start of every word, including minor words
def title_case(text):
    exceptions = ["a", "an", "the", "and", "but", "or", "for", "in", "to", "of"]
    words = text.lower().split()
    result = [words[0].capitalize()]
    
    for word in words[1:]:
        # Separate out the parenthesis since some country names include them, which interfere with capitalization
        stripped = word.strip("()")
        # Get the prefix and suffix if the original word had any
        prefix = "(" if word.startswith("(") else ""
        suffix = ")" if word.endswith(")") else ""

        # If the word isn't in the exception list, capitalize it, and add the prefix and suffix to the word
        capitalized = prefix + (stripped if stripped in exceptions else stripped.capitalize()) + suffix
        result.append(capitalized)

    return ' '.join(result)

# Map for renaming countries to country names available in the world bank data
COUNTRY_NAME_MAP = {
    "United States of America": "United States",
    "Iran (Islamic Republic of)": "Iran, Islamic Rep.",
    "Egypt": "Egypt, Arab Rep.",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Republic of Korea": "Korea, Rep.",
    "Turkey": "Turkiye"
}

# Years we want to search for through the globalewaste country data
YEARS = [
    "2018",
    "2019",
    "2020",
    "2021",
    "2022",
]

# A list of countries we'd like to include in our data set, includes high and low income countries for diversity
COUNTRIES = [
    "argentina",
    "australia",
    "bangladesh",
    "brazil",
    "canada",
    "china",
    "egypt",
    "france",
    "germany",
    "india",
    "indonesia",
    "iran-islamic-republic-of",
    "italy",
    "japan",
    "mexico",
    "netherlands",
    "nigeria",
    "pakistan",
    "philippines",
    "poland",
    "republic-of-korea",
    "russian-federation",
    "saudi-arabia",
    "spain",
    "thailand",
    "turkey",
    "ukraine",
    "united-kingdom-of-great-britain-and-northern-ireland",
    "united-states-of-america",
    "viet-nam",
]

# Generate all the links we want to scrape through
def generate_resource_list():
    resource_array = []

    for country in COUNTRIES:
        for year in YEARS:
            resource_array.append(f"https://globalewaste.org/statistics/country/{country}/{year}/")
    
    return resource_array

# Creates a data set from scraped site data with resources provided by generate_resource_list
def compile_data_set(resource_array):
    # Create a list of rows to then turn into a data frame
    # Better than constantly mutating a data frame one by one
    rows = []
    
    # Scrape all of the data from the provided resource array
    for resource in resource_array:
        # Declare what values we want to scrape from the site
        row = {
            "Country": "",
            "Year": 0,
            "Population": 0,
            "GDP": 0,
            "E_Waste_Collection_Rate": 0,
            "Generated_E_Waste_KT": 0,
            "Collected_E_Waste_KT": 0,
            "Generated_E_Waste_Per_Capita": 0,
        }

        # Send a HTTP GET request to the resource link
        response = requests.get(resource)

        # If we have an invalid status code, keep trying until we do
        # Not the greatest and could potentially sieze up if the resource we're trying to get is unavailable
        # However, the globalewaste site has an unreliable connection and goes down frequently
        # If it were to go down, we'd lose all of our progress if we didn't have this check
        while response.status_code != 200:
            response = requests.get(resource)
            time.sleep(1)

        # Parse the response content through BeautifulSoup to get DOM-like manipulation capabilities
        # Makes finding the data much easier
        document = BeautifulSoup(response.content, features="html.parser")

        # Search for the first element that has the class "country-name"
        country = title_case(document.find(class_="country-name").text.strip())

        # If the country name is a key in the country name map, replace it with the value from said map
        if country in COUNTRY_NAME_MAP:
            country = COUNTRY_NAME_MAP[country]

        # Find the year for the page. We could also just get it from the URL, but this seems simpler
        year = document.find(id="menu-data-select-btn").text.strip()

        # Set the row's country and year values
        row["Country"] = country
        row["Year"] = year

        # Get the country GDP from the world bank data by the country name and year
        gdp = world_bank_data_frame[world_bank_data_frame["Country Name"] == country][year]

        # Parse the GDP and set it to the row value
        row["GDP"] = float(gdp.values[0])

        # Get the population from the document
        population = document.find(class_="pop-number")

        # Format and parse it into an integer so we can use it for training
        population_text = population.text.replace(",", "").strip()
        population_number = int(population_text)

        # Set the row's population to the parsed population
        row["Population"] = population_number

        # Get the overall e-waste collection rate from the resource link
        chart = document.find(class_="circle-chart__percent");

        # Remove percentage sign from the chart value, parse it, and get the decimal form of the percentage
        chart_text = chart.text.replace("%", "").strip()
        chart_value = int(chart_text) / 100

        # Set the row's collection rate to the chart's value
        row["E_Waste_Collection_Rate"] = chart_value

        # In this section, there aren't any specific classes for the data we need to retrieve
        # So, we essentially need to evaluate the header text with the measurement text to ensure we're pulling the right values
        for single_data in document.find_all(class_="single-data"):
            # The single-data content is structured as so:
            # <h3>Waste...</h3>
            # <p>value...</p>
            # <p>measurement...</p>
            h3 = single_data.find("h3")
            header = h3.text.strip()
            p_tags = single_data.find_all("p")
            
            # If we couldn't get any tags, continue to the next single_data item
            if (len(p_tags) == 0):
                continue

            # Get the value from the first p tag
            value = p_tags[0].text

            # Get the measurement from the second p tag
            measurement = p_tags[1].text
            
            # Match values with their corresponding measurements 
            # Pretty self explanatory here on what we're assigning to
            if (header == "E-waste generated" and measurement == "kt"):
                row["Generated_E_Waste_KT"] = int(value)
            elif (header == "E-waste generated" and measurement == "kg per capita"):
                row["Generated_E_Waste_Per_Capita"] = float(value)
            elif (header == "E-waste formally collected" and measurement == "kt"):
                row["Collected_E_Waste_KT"] = int(value)

        # Add the completed row to the row list
        rows.append(row)

        # Half a second delay to prevent potential rate limits
        time.sleep(0.5)
    
    # Return the completed list of rows
    return rows

def main():
    # Generate the resource links
    resource_list = generate_resource_list()

    # Compile the data set
    data_set = compile_data_set(resource_list)
    
    # Turn the data set into a Pandas dataframe
    data_frame = pd.DataFrame(data_set)

    # Save the data set to the repository's data_sets folder
    data_frame.to_csv("./data_sets/e_waste_statistics_2018_2022.csv")

main()