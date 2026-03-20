# E-Waste Analytica

This software was made to learn about the Pandas Data Analysis Library along with some machine learning concepts from the Scikit-Learn library. I was also able to learn how to plot data through the Matplotlib library. The purpose of this project was to answer three questions.

1. Which countries produce the most e-waste per capita?
2. Which countries have the highest recycling rates?
3. What could current e-waste trends look like in the future?

It includes data sourced from the [Global E-waste Statistics Partnership](https://globalewaste.org/) website for 30 countries. However, I couldn't find any historical data, so the oldest e-waste data in  the included set is from 2018, which impedes the model I used from making more accurate predictions. The model I used was a random forest model from the Scikit-Learn library which allowed me to get the most out of the little data I had. It uses current data from the [World Bank Group](https://data.worldbank.org/) to make predictions from current population and country GDP statuses. Since the data wasn't historical and only had data for 2018-2022, it isn't as accurate as I desired, and there are a few outliers. For example, China's predicted 2022 amount was 9,975kt compared to the real world amount of 12,066kt, a 17% difference in results. 

## Instructions for Build and Use

[Software Demo](https://youtu.be/M4Yb-VYupGQ)

Steps to build and/or run the software:

1. Ensure [Python](https://www.python.org/downloads/) is installed on your machine by entering `python --version` in your terminal. 
2. Install the required modules to your system by entering `pip install matplotlib==3.10.8 pandas==3.0.1 scikit-learn==1.8.0 beautifulsoup4==4.14.3` into your terminal
3. Navigate to the downloaded repository folder and enter `python main.py` to run it and display the charts

Instructions for using the software:

1. Run the software from following the steps above. It'll take a second to train the data before showing the charts
2. Once training is complete, the application will display four charts which provide analytical insights to e-waste trends around the world
3. Use the menu bar at the bottom to navigate around the different charts and zoom into specific areas of interest

## Development Environment

To recreate the development environment, you need the following software and/or libraries with the specified versions:

* Python v3.13.12
* Visual Studio Code v1.111.0
* Matplotlib v3.10.8
* Pandas v3.0.1
* Scikit-learn v1.8.0
* BeautifulSoup4 v4.14.3

## Useful Websites to Learn More

I found these websites useful in developing this software:

* [Global E-waste Statistics Partnership](https://globalewaste.org/)
* [World Bank Group](https://data.worldbank.org/)
* [Pandas Tutorial](https://www.w3schools.com/python/pandas/default.asp)
* [Cross Validation in Machine Learning Geeks for Geeks](https://www.geeksforgeeks.org/machine-learning/cross-validation-machine-learning/)
* [Linear Regression in Machine Learning Geeks for Geeks](https://www.geeksforgeeks.org/machine-learning/ml-linear-regression/)
* [Random Forest Regression in Python Geeks for Geeks](https://www.geeksforgeeks.org/machine-learning/random-forest-regression-in-python/)
* [Out-of-Bag Error Wikipedia](https://en.wikipedia.org/wiki/Out-of-bag_error)
* [Mean Squared Error Wikipedia](https://en.wikipedia.org/wiki/Mean_squared_error)
* [R2 Score: Linear Regression, Deependra Verma](https://medium.com/@deependra.verma00/r2-score-linear-regression-e095a1188e87)
* [Matplotlib Documentation](https://matplotlib.org/stable/)

## Future Work

The following items I plan to fix, improve, and/or add to this project in the future:

* [ ] Implement custom filtering terms to better organize data and easily reveal trends
* [ ] Research other sources regarding e-waste and expand the data set for better prediction accuracy
* [ ] Explore other machine learning models and compare their accuracy compared to the random forest model
* [ ] Add a function for easily creating plots rather than needing to configure each one individually
