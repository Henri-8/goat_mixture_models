# Data and Preprocessing
- confirmed exoplanet discoveries as published in the caltech [exoplanet archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PS)
- determine relevant features and remove data points missing these features
- normalize the filtered data to mean=0, variance=1, use logarithmic scaling for features with large magnitudes


# Model
A Gaussian Mixture Model
- fit GMM to the data using soft expectation maximization
- predict label for each datapoint
- determine the amount of clusters $\to$ BIC/AIC

# Sampling
- use MCMC for correlation between parameters and visualize using corner plots


# Checks
- verify that these clusters correspond to astronomical labels (sub-neptunian, ...)

# Bonus
- use determined GMM parameters to impute missing values of exoplanet data observations, which miss one of our chosen relevant features
- plot imputed datapoints into corner plots
- verify performance by splitting dataset into training and testing set, delete some of the features in the testing set and compare true with imputed values


