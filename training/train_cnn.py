"""
Step 3 - PROPOSED METHOD: transfer learning with MobileNetV2 (week 11).

Stage A "feature extraction": the pre-trained network is frozen, only a new last layer is trained.
Stage B "fine-tuning":        the last blocks are unfrozen and trained gently (small learning rate).

Also measures: the "not sure" rule, hard conditions (dark, blur, low resolution), and speed.
Exports the final model to ONNX so the app runs without PyTorch.

Usage: python train_cnn.py <data_folder> <results_folder> <pretrained_weights.pth> [epochs] [final_threshold]

Normal run : train on TRAIN, watch VALIDATION each epoch, choose the "not sure" threshold on VALIDATION, report on TEST.
Final run  : give final_threshold (the value chosen in the normal run). The model is then trained on
             TRAIN + VALIDATION together (more data for the model you ship) and reported on the untouched TEST set.
"""
import json, os, sys, time
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from common import report, to_value, value_probs

torch.manual_seed(0); np.random.seed(0)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FROZEN_BLOCKS = 2          # blocks[0:2] stay frozen in stage B, the rest are fine-tuned
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def augment(img):
    """Random turn, zoom, shift, brightness and contrast - so the model sees notes in many conditions."""
    h = img.shape[0]
    angle = np.random.choice([0, 90, 180, 270]) + np.random.uniform(-20, 20)
    scale = np.random.uniform(0.8, 1.35)
    M = cv2.getRotationMatrix2D((h / 2, h / 2), angle, scale)
    M[:, 2] += np.random.uniform(-0.08, 0.08, 2) * h + (224 - h) / 2
    out = cv2.warpAffine(img, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = cv2.convertScaleAbs(out, alpha=np.random.uniform(0.6, 1.35), beta=np.random.uniform(-25, 25))
    if np.random.rand() < 0.25:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    return out


def centre(img):
    o = (img.shape[0] - 224) // 2
    return img[o:o + 224, o:o + 224]


def to_tensor(batch_uint8):
    x = torch.from_numpy(np.stack(batch_uint8)).permute(0, 3, 1, 2).float() / 255.0
    return ((x - MEAN) / STD).to(DEVICE)


def frozen_part(m, x):
    with torch.no_grad():
        x = m.bn1(m.conv_stem(x))
        for b in m.blocks[:FROZEN_BLOCKS]:
            x = b(x)
    return x


def top_part(m, x):
    for b in m.blocks[FROZEN_BLOCKS:]:
        x = b(x)
    return m.global_pool(m.bn2(m.conv_head(x)))      # pooled features (1280 numbers per image)


@torch.no_grad()
def predict(m, X, prep=centre, bs=64):
    m.eval(); out = []
    for i in range(0, len(X), bs):
        f = top_part(m, frozen_part(m, to_tensor([prep(im) for im in X[i:i + bs]])))
        out.append(torch.softmax(m.classifier(f), 1).cpu())
    return torch.cat(out).numpy()


def main(data, out, weights, epochs=14, final_threshold=None):
    X = {p: np.load(f"{data}/X_{p}.npy") for p in ("train", "val", "test")}
    y = {p: np.load(f"{data}/y_{p}.npy") for p in ("train", "val", "test")}
    n_classes = int(y["train"].max()) + 1
    os.makedirs(out, exist_ok=True)
    final = final_threshold is not None
    if final:
        X["train"] = np.concatenate([X["train"], X["val"]]); y["train"] = np.concatenate([y["train"], y["val"]])

    m = timm.create_model("mobilenetv2_100", pretrained=False)
    m.load_state_dict(torch.load(weights, map_location="cpu"))        # ImageNet pre-trained weights
    m.reset_classifier(n_classes)
    m.to(DEVICE).eval()
    for p in m.parameters():
        p.requires_grad = False

    # ---------- Stage A: feature extraction ----------
    t0 = time.time()
    feats, labels = [], []
    with torch.no_grad():
        for rep in range(3):                                           # 3 augmented copies of the training set
            for i in range(0, len(X["train"]), 64):
                idx = range(i, min(i + 64, len(X["train"])))
                f = top_part(m, frozen_part(m, to_tensor([augment(X["train"][j]) for j in idx])))
                feats.append(f.cpu()); labels.append(torch.from_numpy(y["train"][list(idx)]))
    F, L = torch.cat(feats), torch.cat(labels)
    head = nn.Linear(F.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(40):
        perm = torch.randperm(len(F))
        for i in range(0, len(F), 128):
            b = perm[i:i + 128]
            loss = nn.functional.cross_entropy(head(F[b]), L[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.classifier.load_state_dict(head.state_dict())
    print(f"stage A done in {time.time() - t0:.0f}s", flush=True)
    pA = predict(m, X["test"])
    if not final:
        report("mobilenet_feature_extraction", y["test"], pA.argmax(1), out)

    # ---------- Stage B: fine-tuning ----------
    train_params = [p for b in m.blocks[FROZEN_BLOCKS:] for p in b.parameters()]
    train_params += list(m.conv_head.parameters()) + list(m.bn2.parameters()) + list(m.classifier.parameters())
    for p in train_params:
        p.requires_grad = True
    opt = torch.optim.AdamW(train_params, lr=4e-4, weight_decay=1e-4)
    steps = epochs * ((len(X["train"]) + 31) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=steps)
    counts = np.bincount(y["train"], minlength=n_classes)
    weights = torch.tensor(np.minimum(1.0, np.median(counts) * 2.0 / counts), dtype=torch.float32, device=DEVICE)  # "none" is large: weigh it down
    history = []
    for ep in range(epochs):
        t0 = time.time(); m.eval()
        for mod in list(m.blocks[FROZEN_BLOCKS:]) + [m.conv_head, m.bn2]:
            mod.train()
        perm = np.random.permutation(len(X["train"])); tot = 0.0
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            f = top_part(m, frozen_part(m, to_tensor([augment(X["train"][j]) for j in b])))
            loss = nn.functional.cross_entropy(m.classifier(f), torch.from_numpy(y["train"][b]).to(DEVICE), weight=weights, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        history.append({"epoch": ep + 1, "train_loss": round(tot / len(perm), 4)})
        if not final:
            pv = predict(m, X["val"])
            history[-1]["val_accuracy"] = round(float((to_value(pv.argmax(1)) == to_value(y["val"])).mean()), 4)
        print(history[-1], f"{time.time() - t0:.0f}s", flush=True)

    m.eval()
    pT, pV = predict(m, X["test"]), predict(m, X["val"])

    # ---------- "not sure" rule: pick the threshold on VALIDATION data, report it on TEST ----------
    vV, vT = value_probs(pV), value_probs(pT)
    yV, yT = to_value(y["val"]), to_value(y["test"])
    threshold = final_threshold
    if not final:                            # lowest threshold that is at least 95% right on validation
        for t in np.arange(0.5, 0.96, 0.05):
            keep = vV.max(1) >= t
            threshold = float(round(t, 2))
            if keep.sum() and (vV.argmax(1)[keep] == yV[keep]).mean() >= 0.95:
                break
    curve = []
    for t in [0.0, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9]:
        keep = vT.max(1) >= t
        curve.append({"threshold": t, "answered": round(float(keep.mean()), 4),
                      "accuracy_when_answered": round(float((vT.argmax(1)[keep] == yT[keep]).mean()), 4)})
    keep = vT.max(1) >= threshold

    # ---------- hard conditions ----------
    def dark(im):  return cv2.convertScaleAbs(centre(im), alpha=0.35, beta=0)
    def blur(im):  return cv2.GaussianBlur(centre(im), (9, 9), 0)
    def lowres(im): return cv2.resize(cv2.resize(centre(im), (80, 80)), (224, 224))
    def upside(im): return np.ascontiguousarray(centre(im)[::-1, ::-1])
    hard = {name: round(float((to_value(predict(m, X["test"], fn).argmax(1)) == yT).mean()), 4)
            for name, fn in (("normal", centre), ("dark", dark), ("blurred", blur), ("low_resolution", lowres), ("upside_down", upside))}

    # ---------- export to ONNX (input: RGB image scaled 0..1, output: 15 probabilities) ----------
    class Wrapped(nn.Module):
        def __init__(s, net): super().__init__(); s.net = net
        def forward(s, x): return torch.softmax(s.net((x - MEAN) / STD), 1)
    cpu = m.to("cpu")
    torch.save(cpu.state_dict(), os.path.join(out, "notespeak_mobilenetv2.pth"))     # save first, then export
    onnx_path = os.path.join(out, "notespeak.onnx")
    torch.onnx.export(Wrapped(cpu).eval(), torch.zeros(1, 3, 224, 224), onnx_path,
                      input_names=["image"], output_names=["probs"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    one = (centre(X["test"][0]).astype(np.float32) / 255).transpose(2, 0, 1)[None]
    t0 = time.time()
    for _ in range(50): sess.run(None, {"image": one})
    ms = (time.time() - t0) * 20

    report("mobilenet_fine_tuned_final" if final else "mobilenet_fine_tuned", y["test"], pT.argmax(1), out, {
        "ms_per_image": round(ms, 1), "history": history, "not_sure_threshold": threshold,
        "not_sure_curve": curve, "answered_at_threshold": round(float(keep.mean()), 4),
        "accuracy_when_answered": round(float((vT.argmax(1)[keep] == yT[keep]).mean()), 4),
        "hard_conditions": hard})
    json.dump({"classes": json.load(open(f"{data}/data_card.json"))["classes"], "threshold": threshold},
              open(os.path.join(out, "labels.json"), "w"), indent=2)
    print("hard conditions:", hard); print("not-sure threshold:", threshold, curve)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 14,
         float(sys.argv[5]) if len(sys.argv) > 5 else None)
