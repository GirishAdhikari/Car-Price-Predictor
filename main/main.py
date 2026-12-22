import numpy as np

def regularize(XtX,R):
    XtX = XtX + R * np.eye(XtX.shape[0])
    return XtX

def calc_coeff(data):
    no_of_var = data.shape[1] - 1
    y_mat = data[:,-1].reshape(-1,1)
    x_mat = data[:,np.arange(no_of_var)]

    ones = np.ones(len(data)).reshape(-1,1)
    x_mat = np.concatenate((ones,x_mat), axis = 1)

    c_mat = np.zeros((x_mat.shape[1]+1,1))

    XtX = x_mat.transpose().dot(x_mat)
    XtX = regularize(XtX, R=0.1)
    c_mat = np.linalg.inv((XtX)).dot(x_mat.transpose().dot(y_mat)) # beta = (XtX)^-1.XtY


    
    return x_mat,y_mat,c_mat

def prediction(data, weights):
    prediction = 0

    # data = [city_mpg,popularity,engine_hp,msrp]
    # weights = [bias, city_mpg, popularity, engine_hp]

    prediction = np.dot(data,weights[1:]) + weights[0]

    prediction = np.expm1(prediction)
    
    return prediction

def test_model(test_data,weights):

    m = test_data.shape[0]

    no_of_var = test_data.shape[1] - 1
    y_test = (test_data[:,-1].reshape(-1,1))
    x_test = test_data[:,np.arange(no_of_var)]

    ones = np.ones(len(test_data)).reshape(-1,1)
    x_test = np.concatenate((ones,x_test), axis = 1)

    # Y = x.B
    y_pred = (x_test.dot(weights)).reshape(-1,1)

    # calculate different errors

    # prediciton error
    pred_error = y_test - y_pred

    # sum of squared errors
    sse = (pred_error**2).sum()

    cost_function = (sse)/(2*m)

    # root mean squared error
    rmse = np.expm1(np.sqrt(sse/(2*m)))

    rmse_acceptability = rmse/(np.max(y_test)-np.min(y_test))

    return y_pred, pred_error, sse, cost_function, rmse, rmse_acceptability