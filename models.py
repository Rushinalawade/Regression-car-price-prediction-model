import cars
import pickle
import evaluation_metrics


X_testv = cars.X_encoded_test_scaled  
X_trainv= cars.X_encoded_train_scaled

X_train_scaled = cars.X_encoded_train
X_test_scaled = cars.X_encoded_test
y_train = cars.y_train
y_test = cars.y_test

# lets apply linear regression
from sklearn.linear_model import LinearRegression
reg = LinearRegression()
reg.fit(X_trainv,y_train)

with open("reg.pkl", "wb") as file:
    pickle.dump(reg, file)
    
# lets apply DecisionTreeRegressor
from sklearn.tree import DecisionTreeRegressor
tree_reg = DecisionTreeRegressor(max_depth=7, random_state=0)
tree_reg.fit(X_train_scaled,y_train)

with open("tree_reg.pkl", "wb") as file:
    pickle.dump(tree_reg, file)

# # lets apply Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [6,7,8],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [2, 4]
}
rf_regressor = RandomForestRegressor(random_state=142)

rf_gcv = GridSearchCV(
    estimator=rf_regressor,
    param_grid=param_grid,
    cv=5,           
    scoring='neg_mean_squared_error', 
    verbose=2  
)
rf_gcv.fit(X_train_scaled,y_train)

with open("rf_regressor.pkl", "wb") as file:
    pickle.dump(rf_gcv, file)

