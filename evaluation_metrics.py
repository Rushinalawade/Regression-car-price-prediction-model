from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
import numpy as np

def evaluation_metric(actual,predict,feature):
  MSE  = mean_squared_error(actual, predict)
  RMSE = np.sqrt(MSE)
  MAE = mean_absolute_error(actual, predict)
  r2 = r2_score(actual, predict)
  Adjusted_r2 = 1-(1-r2_score((actual), (predict)))*((feature.shape[0]-1)/(feature.shape[0]-feature.shape[1]-1))
  return {'MSE':MSE,'RMSE':RMSE,'MAE':MAE,'r2':r2,'Adjusted r2':Adjusted_r2}