import cars
import pickle

# lets apply DecisionTreeRegressor
from sklearn.tree import DecisionTreeRegressor
regressor = DecisionTreeRegressor(max_depth=7, random_state=0)
regressor.fit(cars.X_train,cars.y_train)

with open("regressor.pkl", "wb") as file:
    pickle.dump(regressor, file)

# # lets apply Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [8,10,12],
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
rf_gcv.fit(cars.X_train,cars.y_train)

with open("rf_regressor.pkl", "wb") as file:
    pickle.dump(rf_gcv, file)
