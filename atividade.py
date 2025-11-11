import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("data.csv")
print("Dados:")
print(data.head(), "\n")

x = data[["glucose", "bloodpressure"]]
y = data["diabetes"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

modelo = GaussianNB()

modelo.fit(x_train, y_train)

y_pred = modelo.predict(x_test)

acuracia = accuracy_score(y_test, y_pred)

print(f"Previsão: \n{y_pred}\n")
print("Relatório:")
print(classification_report( y_test, y_pred),"\n")
print(f"Acurácia: {acuracia * 100:.2f}%")
