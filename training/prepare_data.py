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

With an everyday-pictures folder it also makes two "hand-held style" composites of every note photo:
the note is cut out and pasted, at a random angle, size and place, onto an everyday picture.
  comp: the flat note on a busy background
  fold: the note folded (half, third, quarter) or crumpled, partly covered, in poor light or low resolution
This teaches the model to read a note the way a webcam sees it in someone's hand.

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


def fold(note, alpha, rng):
    """Show only part of the note, as when it is folded in half, in thirds or in quarters."""
    h, w = alpha.shape
    def cut(a, b, axis, keep):
        n = a.shape[axis]; k = max(12, int(n * keep)); start = 0 if rng.random() < 0.5 else n - k
        sl = [slice(None)] * 2; sl[axis] = slice(start, start + k)
        return a[tuple(sl)], b[tuple(sl)]
    long_axis = 1 if w >= h else 0
    note, alpha = cut(note, alpha, long_axis, rng.choice([0.5, 0.5, 0.33, 0.66]))
    if rng.random() < 0.3:
        note, alpha = cut(note, alpha, 1 - long_axis, 0.5)
    return np.ascontiguousarray(note), np.ascontiguousarray(alpha)


def crumple(note, alpha, rng):
    """Bend the note with a smooth random warp and add light and dark creases."""
    h, w = alpha.shape
    g = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
    def field():
        f = cv2.GaussianBlur(g.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), max(h, w) / 10.0)
        return f / (np.abs(f).max() + 1e-6)
    amp = rng.uniform(0.03, 0.09) * max(h, w)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = xx + field() * amp, yy + field() * amp
    note = cv2.remap(note, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    alpha = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    shade = 1.0 + rng.uniform(0.15, 0.4) * field()
    return np.clip(note * shade[..., None], 0, 255).astype(np.uint8), alpha


def composite(im, bg, rng, hard=False):
    """Cut the note out of its photo and paste it onto another picture. None if no note was found.
    hard=True also folds or crumples the note, covers part of it with a finger-like shape,
    and lowers the picture quality (dark, blurred, low resolution)."""
    box = find_note(im)
    if box is None:
        return None
    x, y, w, h = box
    mask, _ = foreground_mask(im)
    alpha = cv2.resize(mask, (im.shape[1], im.shape[0]))[y:y + h, x:x + w]
    alpha = cv2.GaussianBlur(alpha, (9, 9), 0)
    note = im[y:y + h, x:x + w]
    if hard:
        r = rng.random()
        if r < 0.45:
            note, alpha = fold(note, alpha, rng)
        elif r < 0.75:
            note, alpha = crumple(note, alpha, rng)
        else:
            note, alpha = crumple(*fold(note, alpha, rng), rng)
        h, w = alpha.shape
    S = 640
    bg = cv2.resize(bg, (S, S), interpolation=cv2.INTER_AREA)
    scale = rng.uniform(0.28, 0.85) * S / max(w, h)            # note takes 28% to 85% of the frame
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), scale)
    M[0, 2] += rng.uniform(0.3, 0.7) * S - w / 2
    M[1, 2] += rng.uniform(0.3, 0.7) * S - h / 2
    note_w = cv2.warpAffine(note, M, (S, S))
    a = (cv2.warpAffine(alpha, M, (S, S)).astype(np.float32) / 255)[..., None]
    out = (bg * (1 - a) + note_w * a).astype(np.uint8)
    if hard and rng.random() < 0.5:                              # a thumb or fingers over one edge of the note
        ys, xs = np.nonzero(a[..., 0] > 0.5)
        if len(xs):
            i = rng.randrange(len(xs))
            skin = (rng.randint(90, 150), rng.randint(120, 175), rng.randint(170, 230))
            layer = out.copy()
            cv2.ellipse(layer, (int(xs[i]), int(ys[i])), (rng.randint(30, 80), rng.randint(60, 150)), rng.uniform(0, 180), 0, 360, skin, -1)
            out = cv2.addWeighted(cv2.GaussianBlur(layer, (7, 7), 0), 0.92, out, 0.08, 0)
    if rng.random() < 0.5:                                      # webcams are soft and noisy
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if hard and rng.random() < 0.3:                              # low resolution
        k = rng.choice([160, 200, 260])
        out = cv2.resize(cv2.resize(out, (k, k), interpolation=cv2.INTER_AREA), (S, S))
    lo = 0.45 if hard else 0.7
    return cv2.convertScaleAbs(out, alpha=rng.uniform(lo, 1.25), beta=rng.uniform(-20, 20))


def load(item):
    """item is a file path, (path, "patch") for a background patch, or (path, "comp", background path)."""
    if isinstance(item, tuple) and item[1] == "patch":
        return background_patch(cv2.imread(item[0]), random.Random(item[0]))
    if isinstance(item, tuple) and item[1] in ("comp", "fold"):
        return composite(cv2.imread(item[0]), cv2.imread(item[2]), random.Random(item[0] + item[1]), hard=item[1] == "fold")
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
    part_of = {}
    for i, f in enumerate(extra):
        part_of[f] = "test" if i % 20 < 3 else "val" if i % 20 < 6 else "train"
        rows.append((f, NONE, part_of[f]))
    if everyday:                                   # composites use backgrounds from their own split only
        pools = {p: [f for f in extra if part_of[f] == p] for p in ("train", "val", "test")}
        notes = [(f, ci, p) for f, ci, p in rows if ci != NONE and isinstance(f, str)]
        rows += [((f, "comp", random.choice(pools[p])), ci, p) for f, ci, p in notes]     # flat note, busy background
        rows += [((f, "fold", random.choice(pools[p])), ci, p) for f, ci, p in notes]     # folded, crumpled, covered, poor light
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
        np.save(os.path.join(out, f"comp_{part}.npy"), np.array([{"comp": 1, "fold": 2}.get(f[1], 0) if isinstance(f, tuple) else 0 for f, _ in sel]))
        np.save(os.path.join(out, f"X_{part}.npy"), X)
        np.save(os.path.join(out, f"y_{part}.npy"), np.array([ci for _, ci in sel], np.int64))
        counts[part] = len(sel); none_counts[part] = sum(1 for _, ci in sel if ci == NONE)
        print(part, X.shape, f"note found in {found}" if crop else "")
    json.dump({"classes": CLASSES, "values": VALUES, "size": SIZE,
               "counts": counts, "none_counts": none_counts},
              open(os.path.join(out, "data_card.json"), "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) < 4 or sys.argv[3] == "crop", sys.argv[4] if len(sys.argv) > 4 else None)
