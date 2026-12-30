"""
Step 1 - prepare the data.

Reads the public dataset (folders named like 500_front, 500_back), then makes a
LEAK-SAFE split. The photos were taken in bursts (many shots of the same note on the
same table within seconds). If burst-mates land in both train and test, test accuracy
looks better than it really is. So whole bursts ("sessions") go to one side only.

It also builds the "none" class (pictures with no note), from three sources:
  1. plain background patches cut from the dataset photos, away from the note
  2. a folder of everyday pictures (animals, objects, rooms), if you give one
  3. your own photos saved under the label "none"

Usage: python prepare_data.py <dataset_folder> <output_folder> crop [everyday_pictures_folder]
"""
import glob, os, re, sys, json, random
import cv2
import numpy as np
from find_note import find_note, crop_square, foreground_mask

SIZE = 256            # images are stored at 256x256, cropped to 224 during training
GAP_SECONDS = 90      # a pause longer than this starts a new session
VALUES = ["10", "20", "50", "100", "500", "1000", "5000"]
CLASSES = [f"{v}_{s}" for v in VALUES for s in ("front", "back")] + ["none"]
NONE = len(CLASSES) - 1
PATCH_EVERY = 4        # cut one background patch from every 4th photo


def stamp(path):
    m = re.search(r"(\d{8})(\d{6})", os.path.basename(path))
    if not m:
        return None
    d, t = m.groups()
    days = int(d[:4]) * 372 + int(d[4:6]) * 31 + int(d[6:8])
    return days * 86400 + int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6])


def sessions_for(files):
    files = sorted(files, key=lambda f: (stamp(f) or 0, f))
    groups, last = [], None
    for f in files:
        s = stamp(f)
        if last is None or s is None or s - last > GAP_SECONDS:
            groups.append([])
        groups[-1].append(f)
        last = s
    return groups


def background_patch(im, rng):
    """A square patch that contains (almost) only background, or None."""
    mask, s = foreground_mask(im)
    h, w = mask.shape
    for _ in range(12):
        side = rng.randint(int(0.3 * min(h, w)), int(0.75 * min(h, w)))
        x, y = rng.randint(0, w - side), rng.randint(0, h - side)
        if mask[y:y + side, x:x + side].mean() < 255 * 0.02:
            return im[int(y / s):int((y + side) / s), int(x / s):int((x + side) / s)]
    return None


def load(item):
    """item is a file path, or (file path, "patch") for a background patch."""
    if isinstance(item, tuple):
        return background_patch(cv2.imread(item[0]), random.Random(item[0]))
    return cv2.imread(item)


def main(src, out, crop=True, everyday=None):
    random.seed(7)
    os.makedirs(out, exist_ok=True)
    rows = []
    for ci, c in enumerate(CLASSES[:-1]):
        files = [f for f in glob.glob(os.path.join(src, "*", c, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        groups = sessions_for(files)
        random.shuffle(groups)
        n, test, val, train = len(files), [], [], []
        for g in groups:
            if len(test) < 0.15 * n:
                test += g
            elif len(val) < 0.15 * n:
                val += g
            else:
                train += g
        for part, fs in (("train", train), ("val", val), ("test", test)):
            rows += [(f, ci, part) for f in fs]
            rows += [((f, "patch"), NONE, part) for f in fs[::PATCH_EVERY]]      # background patches stay in the same split
        print(f"{c:<11} {n:4d} photos, {len(groups):3d} sessions -> train {len(train)}, val {len(val)}, test {len(test)}")

    extra = [f for f in glob.glob(os.path.join(src, "*", "none", "*")) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if everyday:
        extra += sorted(f for f in glob.glob(os.path.join(everyday, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    random.shuffle(extra)
    for i, f in enumerate(extra):
        rows.append((f, NONE, "test" if i % 20 < 3 else "val" if i % 20 < 6 else "train"))
    print(f"none: {sum(1 for r in rows if r[1] == NONE)} pictures ({len(extra)} everyday or own, the rest background patches)")

    counts, none_counts = {}, {}
    for part in ("train", "val", "test"):
        sel = [(f, ci) for f, ci, p in rows if p == part]
        X = np.zeros((len(sel), SIZE, SIZE, 3), np.uint8); found = 0; keep = []
        for i, (f, _) in enumerate(sel):
            im = load(f)
            if im is None:
                continue
            keep.append(i)
            if crop:
                box = find_note(im); found += box is not None
                im = crop_square(im, box)
            X[i] = cv2.cvtColor(cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        X, sel = X[keep], [sel[i] for i in keep]
        np.save(os.path.join(out, f"X_{part}.npy"), X)
        np.save(os.path.join(out, f"y_{part}.npy"), np.array([ci for _, ci in sel], np.int64))
        counts[part] = len(sel); none_counts[part] = sum(1 for _, ci in sel if ci == NONE)
        print(part, X.shape, f"note found in {found}" if crop else "")
    json.dump({"classes": CLASSES, "values": VALUES, "size": SIZE,
               "counts": counts, "none_counts": none_counts},
              open(os.path.join(out, "data_card.json"), "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) < 4 or sys.argv[3] == "crop", sys.argv[4] if len(sys.argv) > 4 else None)
