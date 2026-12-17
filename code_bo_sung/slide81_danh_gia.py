# Slide 81-82 - Danh gia mo hinh tren du lieu chua dung de huan luyen
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000,
                    random_state=0).fit(sc.transform(X_tr), y_tr)

pred = mlp.predict(sc.transform(X_te))          # dữ liệu chưa dùng để huấn luyện
print("Accuracy:", round(accuracy_score(y_te, pred), 3))
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=load_iris().target_names))
