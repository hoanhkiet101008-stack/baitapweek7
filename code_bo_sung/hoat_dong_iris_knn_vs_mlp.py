# Slide 83 - Hoat dong tren lop: phan loai hoa Iris bang scikit-learn,
# chay k-NN va MLP, so sanh do chinh xac tren tap kiem tra.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()

def bo_mo_hinh():
    return {"k-NN k=5 (du lieu goc)": KNeighborsClassifier(n_neighbors=5),
            "k-NN k=5 (chuan hoa)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
            "MLP (16,8) (chuan hoa)": make_pipeline(StandardScaler(),
                                                   MLPClassifier((16, 8), max_iter=2000, random_state=0))}

# 1) Cung tap kiem tra nhu slide 28/62: 30% = 45 mau, random_state=42
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("1) Tap kiem tra co dinh (45 mau, random_state=42)")
for ten, m in bo_mo_hinh().items():
    acc = m.fit(X_tr, y_tr).score(X_te, y_te)
    print(f"   {ten:24s} accuracy = {acc:.3f}  ({round(acc * len(y_te))}/{len(y_te)})")

# 2) 20 lan chia ngau nhien: chenh lech co on dinh khong?
kq = {ten: [] for ten in bo_mo_hinh()}
for seed in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    for ten, m in bo_mo_hinh().items():
        kq[ten].append(m.fit(a, c).score(b, d))
print("2) 20 lan chia train/test ngau nhien (random_state = 0..19)")
for ten, v in kq.items():
    print(f"   {ten:24s} trung binh = {np.mean(v):.3f} +/- {np.std(v, ddof=1):.3f}")
k_nn, mlp = np.array(kq["k-NN k=5 (du lieu goc)"]), np.array(kq["MLP (16,8) (chuan hoa)"])
print(f"   k-NN (du lieu goc) hon MLP: {(k_nn > mlp).sum()} lan | hoa: {(k_nn == mlp).sum()} lan"
      f" | MLP hon: {(k_nn < mlp).sum()} lan")

# 3) Kiem tra cheo 5 phan tren ca 150 mau (chuan hoa nam trong pipeline)
print("3) Kiem tra cheo 5 phan")
for ten, m in bo_mo_hinh().items():
    s = cross_val_score(m, X, y, cv=5)
    print(f"   {ten:24s} {s.mean():.3f} +/- {s.std():.3f}")
