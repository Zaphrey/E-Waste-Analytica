import pandas
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Population data source:
# https://data.worldbank.org/indicator/SP.POP.TOTL

# GDP data source:
# https://data.worldbank.org/indicator/NY.GDP.MKTP.CD

# E-Waste 2018-2022 source 
# https://globalewaste.org/statistics
# NOTE: Unreliable connection; takes a while to automatically scrape the data

world_bank_data_frame = pandas.read_csv("./data_sets/API_NY.GDP.MKTP.CD_DS2_en_csv_v2_133326.csv", skiprows=4)
world_population_data_frame = pandas.read_csv("./data_sets/API_SP.POP.TOTL_DS2_en_csv_v2_61.csv", skiprows=4)
data_frame_e_waste = pandas.read_csv("./data_sets/e_waste_statistics_2018_2022.csv")

PLOT_TEXT_TILT = 45
PLOT_X_AXIS_FONT_SIZE = 8
PLOT_BAR_FONT_SIZE = 6

# Predict two years forwards
YEARS_TO_PREDICT = [ 2023, 2024 ]

def predict_country_ewaste(model, country_name, year):

    population = int(world_population_data_frame[world_population_data_frame["Country Name"] == country_name][str(year)].values[0])
    gdp = float(world_bank_data_frame[world_bank_data_frame["Country Name"] == country_name][str(year)].values[0])
    gdp_per_capita = gdp / population
    country_year_data = pandas.DataFrame([{
        "Year": year,
        "Population": population,
        "GDP": gdp,
        "GDP_Per_Capita": gdp_per_capita,
        "E_Waste_Collection_Rate": data_frame_e_waste[data_frame_e_waste["Country"] == country_name]["E_Waste_Collection_Rate"].mean(),
    }])

    country_prediction = model.predict(country_year_data)

    country_year_data["Country"] = country_name
    country_year_data["Generated_E_Waste_KT"] = country_prediction[0]
    country_year_data["Generated_E_Waste_Per_Capita"] = country_prediction[0] * 1000 * 1000 / population
    country_year_data["Collected_E_Waste_KT"] = data_frame_e_waste[data_frame_e_waste["Country"] == country_name]["Collected_E_Waste_KT"].mean()

    return country_year_data

def train_random_forest():
    # What features do we want to train it from?
    x = data_frame_e_waste[["Year", "Population", "GDP", "GDP_Per_Capita", "E_Waste_Collection_Rate"]]

    # What's our target to predict?
    y = data_frame_e_waste["Generated_E_Waste_KT"]

    # Split the data into training sets and testing sets.
    # 20% of the data gets turned into tests and the rest, training data
    # random_state=42 ensures we get the same split each time.
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # The Random Forest regressor model randomly splits the data set between a set of decision trees,
    # and once each tree is trained, the model takes the prediction of them and averages them to 
    # make a prediction. This process helps prevent overfitting and helps make the predictions more stable
    random_forest = RandomForestRegressor(n_estimators=100, random_state=42, oob_score=True)
    random_forest.fit(x_train, y_train)

    forest_predictions = random_forest.predict(x_test)

    print("Random Forest:")
    # https://en.wikipedia.org/wiki/Out-of-bag_error
    # Out-of-Bag score, evaluates the model's performance by using samples not seen by single trees in training
    # It tells us the mean prediction error 
    print(F"   OOB Score: {random_forest.oob_score_}")

    # https://en.wikipedia.org/wiki/Mean_squared_error
    # The average squared difference between predicted and true values, kind of similar to standard deviation
    print(f"         MSE: {mean_squared_error(y_test, forest_predictions):.2f}")

    # https://medium.com/@deependra.verma00/r2-score-linear-regression-e095a1188e87
    # r2 score tells us how well the model fits to the data at a range between 0-1
    # If the score returns 0, then the model isn't fitting the data at all
    # The higher the score, the better the model fits. Anything too close to 1 exactly
    # tells us if the model is over fitting the data
    print(f"         R^2: {r2_score(y_test, forest_predictions):.4f}")

    # Divide the samples into groups based on the country name
    # This is necessary to split our cross validation into groups by country name
    # Otherwise, we risk training and testing on the same country, which isn't desired
    
    # This is purely used for selecting the folds we're looking to cross validate from
    # It helps us see how well the model generalizes for unseen countries

    # n_splits is just how many folds we're going to split the data into, completely arbitrary
    # For our scenario, the data set contains information for 30 countries total
    # and when split, we get 6 countries per test fold, and 24 total for training folds
    group_k_folds = GroupKFold(n_splits=5)
    groups = data_frame_e_waste["Country"]

    random_forest_cross_evaluation = cross_val_score(random_forest, x, y, cv=group_k_folds.split(x, y, groups), scoring="r2")

    print(f"Random Forest Cross Validation R^2: {random_forest_cross_evaluation.mean():.4f} Standard Deviation: {random_forest_cross_evaluation.std():.4f}")

    return random_forest

def main():
    global data_frame_e_waste
    # Add a "GDP_Per_Capita" column since I didn't account for that at first when scraping the data
    data_frame_e_waste["GDP_Per_Capita"] = data_frame_e_waste["GDP"] / data_frame_e_waste["Population"] 

    # Call the train_random_forest function and start training it off of the data_frame_e_waste data set
    random_forest = train_random_forest()

    # Get a list of each unique country
    countries = data_frame_e_waste["Country"].unique()

    # Add predicted e-waste rows into the data set
    predicted_rows = []
    for country in countries:
        for year in YEARS_TO_PREDICT:
            # For each year we want to predict and have the available data to supplement to them, 
            # call the predict_country_ewaste function to predict the waste for that country and year
            # Once it's been predicted, add it to the predicted rows list
            predicted_rows.append(predict_country_ewaste(random_forest, country, year))

    # Add the predicted values to the current data set
    data_frame_e_waste = pandas.concat([data_frame_e_waste] + predicted_rows, ignore_index=True)
    
    real_legend = mpatches.Patch(color="steelblue", label="Real Data")
    predicted_legend = mpatches.Patch(color="orange", label="Predicted Data")

    fig = plt.figure(figsize=(10, 6))
    fig.legend(handles=[real_legend, predicted_legend])
    fig.suptitle("Global E-Waste Trends Over 30 Countries")

    # Create our figure plots. Three on the top, and one on the bottom spread across the figure
    plot_e_waste_per_capita = plt.subplot2grid((5, 6), (1, 0), colspan=2, rowspan=2)
    plot_recycling_rate = plt.subplot2grid((5, 6), (1, 2), colspan=2, rowspan=2)
    plot_predicted_waste = plt.subplot2grid((5, 6), (1, 4), colspan=2, rowspan=2)
    plot_global_trend = plt.subplot2grid((5, 6), (3, 0), colspan=6, rowspan=2)

    # PLOT 1

    # Top e-waste producing countries in 2022 from our data set
    # This is the most recent real world data we have available in the data set
    e_waste_2022 = data_frame_e_waste[data_frame_e_waste["Year"] == 2022]

    # Sort the top 2022 values from highest to lowest
    top_2022 = e_waste_2022.sort_values(by=["Generated_E_Waste_Per_Capita"], \
                                        # From the top 10 values, get the country, year, and generated e-waste per capita columns
                                        ascending=False)[["Country", "Year", "Generated_E_Waste_Per_Capita"]].head(10)

    # Create a bar chart for the e-waste per capita 2022 trend
    bars_a = plot_e_waste_per_capita.bar(top_2022["Country"], top_2022["Generated_E_Waste_Per_Capita"])

    # Configure the x values and tilt them so they're readable and don't cross over each other
    plt.setp(plot_e_waste_per_capita.get_xticklabels(), rotation=PLOT_TEXT_TILT, ha="right", fontsize=PLOT_X_AXIS_FONT_SIZE)

    # Set the y limit to 30kg/person for additional padding 
    plot_e_waste_per_capita.set_ylim(0, 30)
    plot_e_waste_per_capita.set_title("Top 10 Countries by E-Waste\nGeneration Per Capita 2022")
    plot_e_waste_per_capita.set_ylabel("kg/person")
    
    # Add value labels to the bars on the chart for easy readability
    for bar in bars_a:
        # Aligns the text for each bar at the center of the bar, and slightly above the bar
        # This allows us to easily display the top values for each bar
        plot_e_waste_per_capita.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, 
                f"{round(bar.get_height())}kg", ha="center", va="bottom", fontsize=PLOT_BAR_FONT_SIZE)
    
    # PLOT 2

    # Display a chart on the top 10 countries with the highest e-waste collection rate in 2022
    generated_vs_collected = e_waste_2022.groupby("Country")[["Generated_E_Waste_KT", "E_Waste_Collection_Rate"]].mean()\
                            .sort_values(by=["E_Waste_Collection_Rate"], ascending=False).head(10)
    # Create a bar chart for recycling rate
    bars_b = plot_recycling_rate.bar(generated_vs_collected.index, generated_vs_collected["E_Waste_Collection_Rate"])

    # Configure the x values and tilt them so they're readable and don't cross over each other
    plt.setp(plot_recycling_rate.get_xticklabels(), rotation=PLOT_TEXT_TILT, ha="right", fontsize=PLOT_X_AXIS_FONT_SIZE)

    # Since the recycling percentage is a value from 0-1, 
    # we scale the y limit up by 0.1 for additional padding
    plot_recycling_rate.set_ylim(0, 1.1)
    plot_recycling_rate.set_title("Top 10 Countries by E-Waste\nRecycling Rate 2022")
    plot_recycling_rate.set_ylabel("Recycling Rate")
    
    # Add value labels to the bars on the chart for easy readability
    for bar in bars_b:
        # Aligns the text for each bar at the center of the bar, and slightly above the bar
        # This allows us to easily display the top values for each bar
        plot_recycling_rate.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), 
                f"{int(float(bar.get_height()) * 100)}%", ha="center", va="bottom", fontsize=PLOT_BAR_FONT_SIZE)

    # PLOT 3

    # Get the predicted values for each country in 2023
    # Sort them by their predicted waste from highest to lowest and select the top ten values    
    predicted_2023 = data_frame_e_waste[data_frame_e_waste["Year"] == 2023]\
                    .sort_values(by=["Generated_E_Waste_Per_Capita"], ascending=False).head(10)
    
    # Create a bar chart for the predicted values
    bars_c = plot_predicted_waste.bar(predicted_2023["Country"], predicted_2023["Generated_E_Waste_Per_Capita"], color=["orange"])

    # Configure the x values and tilt them so they're readable and don't cross over each other
    plt.setp(plot_predicted_waste.get_xticklabels(), rotation=PLOT_TEXT_TILT, ha="right", fontsize=PLOT_X_AXIS_FONT_SIZE)

    # Set the y limit to 30kg/person for additional padding 
    plot_predicted_waste.set_ylim(0, 40)
    plot_predicted_waste.set_title("Predicted Top 10 E-Waste\nProducing Countries 2023")
    plot_predicted_waste.set_ylabel("kg/person")

    # Add value labels to the bars on the chart for easy readability
    for bar in bars_c:
        # Aligns the text for each bar at the center of the bar, and slightly above the bar
        # This allows us to easily display the top values for each bar
        plot_predicted_waste.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), 
                f"{round(bar.get_height())}kg", ha="center", va="bottom", fontsize=PLOT_BAR_FONT_SIZE)
        
    # PLOT 4

    # Get the global e-waste sum for each country by year, including predicted years
    global_sum = data_frame_e_waste.groupby("Year")["Generated_E_Waste_KT"].sum()

    # Create a colors list for each bar which sets predicted values to orange, and real values to blue
    colors_d = ["orange" if int(year) in YEARS_TO_PREDICT else "steelblue" for year in global_sum.index.astype(str)]
    # Create a bar chart for the global trend
    bars_d = plot_global_trend.bar(global_sum.index.astype(str), global_sum.values, color=colors_d)

    # Configure the x values and tilt them so they're readable and don't cross over each other
    plt.setp(plot_global_trend.get_xticklabels(), rotation=PLOT_TEXT_TILT, ha="right", fontsize=PLOT_X_AXIS_FONT_SIZE)

    # Add 10000 to the highest value in the global_sum for some additional padding
    plot_global_trend.set_ylim(0, global_sum.values.max() + 10000)
    plot_global_trend.set_title(f"Global Generated E-Waste Trend in Kilotons ({global_sum.index.min()}-{global_sum.index.max()})")
    plot_global_trend.set_ylabel("E-Waste in Kilotons")

    # Add value labels to the bars on the chart for easy readability
    for bar in bars_d:
        # Aligns the text for each bar at the center of the bar, and slightly above the bar
        # This allows us to easily display the top values for each bar
        plot_global_trend.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), 
                f"{round(bar.get_height())}kt", ha="center", va="bottom", fontsize=PLOT_BAR_FONT_SIZE)

    # Adjusts sub plot padding to help minimize charts from overlapping with each other
    plt.tight_layout()

    # Displays the chart
    plt.show()
    
main()
