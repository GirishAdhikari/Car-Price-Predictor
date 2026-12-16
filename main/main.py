import numpy as np

def calc_coeff(data):
    no_of_var = data.shape[1] - 1
    y_mat = data[:,-1].reshape(-1,1)
    x_mat = data[:,np.arange(no_of_var)]

    ones = np.ones(len(data)).reshape(-1,1)
    x_mat = np.concatenate((ones,x_mat), axis = 1)

    c_mat = np.zeros((x_mat.shape[1]+1,1))

    c_mat = np.linalg.inv((x_mat.transpose().dot(x_mat))).dot(x_mat.transpose().dot(y_mat)) # beta = (XtX)^-1.XtY
    
    return x_mat,y_mat,c_mat

def prediction(data, weights):
    prediction = 0

    # data = [city_mpg,popularity,engine_hp,msrp]
    
    city_mpg = data[0]
    popularity = data[1]
    engine_hp = data[2]

    # weights = [bias, city_mpg, popularity, engine_hp]

    prediction = weights[0] + weights[1] * city_mpg + weights[2]*popularity + weights[3]*engine_hp
    
    return prediction[0]