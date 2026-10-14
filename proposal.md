# project idea

## hypothesis:
Within exoplanet data there are statistically distinct clusters of types of exoplanets that can be detected using GMMs
- secondary: these correspond to know labels (e.g. jupiter like hot cold warm, sub neptunes etc)

## data:
for this project the exoplanet database of the nasa archive is used:
https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PS
(common database for exoplanet research)

## structure:
### data preprocessing:
- filtering out planets where all key parameters are available
- normalizing the filtered planets/data (mean = 0, variance = 1) also log because of orders magnitudes 

### first modelling:

- can we test which parameters are relevant?
    - feature selection
    - so like leave one information out and look at clusters

- maybe do a simple k-means first and see how it performs
    - this can than also address problems of k-means and then why we look into gmms


### main modelling:
- planetary vs planetary + stellar modeling

- BIC and AIC will be used to compute the optimal number of clusters
- gaussian mixture models will be employed to fit on the trianing data and used for validation on k-fold splits (guess this would be reasonable to see if points always get assigned into the same cluster)

- map clusters to known types of exoplanets



---

# Data and Preprocessing
- confirmed exoplanet discoveries as published in the caltech [exoplanet archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PS)
- determine relevant features and remove data points missing these features
- normalize the filtered data to mean=0, variance=1, use logarithmic scaling for features with large magnitudes


# Model
A Gaussian Mixture Model
- determine the amount of clusters 
- fit GMM to the data using soft expectation maximization
- predict label for each datapoint

# Sampling

# Checks

