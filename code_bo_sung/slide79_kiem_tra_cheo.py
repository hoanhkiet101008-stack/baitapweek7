# Slide 79 - Kiem tra cheo 5 phan tren Iris.
# Slide dung lai mlp, knn, sc tu cac slide truoc; o day tao lai de file chay doc lap.
# knn: KNeighborsClassifier(5) (k=5 nhu slide 28, ban scikit-learn).
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
knn = KNeighborsClassifier(n_neighbors=5)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)

models = {"Cây quyết định": DecisionTreeClassifier(max_depth=3, random_state=0),
          "k-NN": knn, "MLP": mlp}
for name, m in models.items():
    s = cross_val_score(m, sc.transform(X), y, cv=5)      # kiểm tra chéo 5 phần
    print(f"{name:15s} {s.mean():.3f} ± {s.std():.3f}")
