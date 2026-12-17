# Slide 62 - Mang no-ron (sklearn): 2 lop an phan loai Iris
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)                 # chỉ học tham số trên tập train
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000,
                    random_state=0)             # 2 lớp ẩn: 16 và 8 nơ-ron
mlp.fit(sc.transform(X_tr), y_tr)
print("MLP accuracy:", round(mlp.score(sc.transform(X_te), y_te), 3))
