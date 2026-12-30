"""
Step 2 - BASELINE: the classic method from weeks 6-7.

ORB keypoints -> Bag of Visual Words (k-means vocabulary) -> histogram -> SVM.
A second version adds an HSV colour histogram (week 2), because notes are colour-coded.

Usage: python train_baseline.py <data_folder> <results_folder>
"""
import sys, time, pickle, os
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC
from common import report

K = 300  # number of visual words


def descriptors(img_rgb, orb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, des = orb.detectAndCompute(gray, None)
    return des if des is not None else np.zeros((0, 32), np.uint8)


def histograms(des_list, kmeans):
    H = np.zeros((len(des_list), K), np.float32)
    for i, d in enumerate(des_list):
        if len(d):
            words = kmeans.predict(d.astype(np.float32))
            H[i] = np.bincount(words, minlength=K)
            H[i] /= H[i].sum()
    return H


def colour_hist(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    return h / h.sum()


def main(data, out):
    orb = cv2.ORB_create(nfeatures=400)
    X = {p: np.load(f"{data}/X_{p}.npy") for p in ("train", "test")}
    y = {p: np.load(f"{data}/y_{p}.npy") for p in ("train", "test")}
    des = {p: [descriptors(im, orb) for im in X[p]] for p in X}

    stack = np.vstack(des["train"]).astype(np.float32)
    kmeans = MiniBatchKMeans(n_clusters=K, random_state=0, n_init=3, batch_size=4096).fit(stack)
    H = {p: histograms(des[p], kmeans) for p in des}

    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(H["train"], y["train"])

    t = time.time()
    for im in X["test"][:100]:
        svm.predict(histograms([descriptors(im, orb)], kmeans))
    ms = (time.time() - t) * 10

    report("baseline_orb_bovw_svm", y["test"], svm.predict(H["test"]), out, {"ms_per_image": round(ms, 1)})

    # version 2: shape words + colour
    C = {p: np.array([colour_hist(im) for im in X[p]], np.float32) for p in X}
    HC = {p: np.hstack([H[p], C[p]]) for p in X}
    svm2 = SVC(kernel="rbf", C=10, gamma="scale").fit(HC["train"], y["train"])
    report("baseline_plus_colour", y["test"], svm2.predict(HC["test"]), out, {"ms_per_image": round(ms + 1, 1)})
    pickle.dump({"kmeans": kmeans, "svm": svm}, open(os.path.join(out, "baseline.pkl"), "wb"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
