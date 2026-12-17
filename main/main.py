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
    # weights = [bias, city_mpg, popularity, engine_hp]

    prediction = weights[0]
    for i in range(len(weights)-1):
        prediction = prediction + weights[i+1]*data[i]

    prediction = np.expm1(prediction)
    
    return prediction

def test_model(test_data,weights):

    no_of_var = test_data.shape[1] - 1
    y_test = (test_data[:,-1].reshape(-1,1))
    x_test = test_data[:,np.arange(no_of_var)]

    ones = np.ones(len(test_data)).reshape(-1,1)
    x_test = np.concatenate((ones,x_test), axis = 1)

    # Y = x.B
    y_pred = (x_test.dot(weights)).reshape(-1,1)

    y_test = np.expm1(y_test)
    y_pred = np.expm1(y_pred)

    # calculate different errors

    # prediciton error
    pred_error = y_test - y_pred

    # sum of squared errors
    sse = (pred_error**2).sum()

    return y_pred, pred_error, sse