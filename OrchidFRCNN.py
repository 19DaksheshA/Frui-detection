import os, zipfile, math, random, json
import numpy as np
import cv2
import matplotlib.pyplot as plt

try:
    from google.colab import files
    COLAB = True
except Exception:
    COLAB = False


ZIP_PATH = "/content/my new.zip"   
DATA_ROOT = "/content/dataset"
MAX_SAMPLES = 8        
VIS_SAMPLES = 3        
PX_TO_CM = 0.1         
FRUIT_DENSITY = 0.6    
GRID_COLS = 3          


def try_download(path):
    if COLAB and os.path.exists(path):
        try:
            files.download(path)
        except Exception:
            pass


os.makedirs(DATA_ROOT, exist_ok=True)
if not os.path.exists(ZIP_PATH):
    raise FileNotFoundError(f"Zip not found at {ZIP_PATH} — upload it to Colab first.")
with zipfile.ZipFile(ZIP_PATH, 'r') as z:
    z.extractall(DATA_ROOT)
print("Dataset extracted to:", DATA_ROOT)


def gather_images(root, max_count=MAX_SAMPLES):
    def list_in(folder):
        if not os.path.isdir(folder):
            return []
        return [os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(('.jpg','.jpeg','.png'))]
    imgs = list_in(os.path.join(root, "train")) + list_in(os.path.join(root, "valid")) + list_in(os.path.join(root, "test"))
    if len(imgs) == 0:
        
        imgs = []
        for rootdir, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    imgs.append(os.path.join(rootdir, f))
    imgs = sorted(imgs)
    return imgs[:max_count]

image_paths = gather_images(DATA_ROOT, MAX_SAMPLES)
if len(image_paths) == 0:
    raise RuntimeError("No images found in the extracted dataset. Check the zip contents.")
print(f"Using {len(image_paths)} images (sample):")
for p in image_paths[:5]:
    print("  ", p)


def detect_fruits_mask(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    ranges = [
        ((0, 60, 40), (10, 255, 255)),     
        ((160, 60, 40), (179, 255, 255)),  
        ((10, 90, 40), (25, 255, 255)),    
        ((25, 40, 40), (75, 255, 255)),    
    ]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.bitwise_or(mask, m)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80:
            continue
        x,y,w,h = cv2.boundingRect(c)
        cx,cy = x + w//2, y + h//2
        detections.append({"bbox":(x,y,w,h), "centroid":(cx,cy), "area":area})
    return detections, mask


def synth_depth(img_shape, detections, background_depth=5.0):
    h,w = img_shape[:2]
    depth = np.ones((h,w), dtype=np.float32) * background_depth
    areas = [d['area'] for d in detections] if len(detections)>0 else [0]
    minA = max(20, min(areas))
    maxA = max(areas) if len(areas)>0 else minA
    for d in detections:
        x,y,wbox,hbox = d['bbox']
        a = d['area']
        rel = 0.5 if maxA==minA else (a - minA) / (maxA - minA)
        
        z = 0.5 + (1 - rel) * 2.5 + np.random.normal(0, 0.03)
        cx,cy = d['centroid']
        
        cv2.circle(depth, (cx,cy), int(max(wbox,hbox)//2), float(z), -1)
    
    depth = cv2.GaussianBlur(depth, (7,7), 0)
    return depth


def estimate_yield(d, depth, px_to_cm=PX_TO_CM, density=FRUIT_DENSITY):
    x,y,wbox,hbox = d['bbox']
    cx,cy = d['centroid']
    
    cy = np.clip(int(cy), 0, depth.shape[0]-1)
    cx = np.clip(int(cx), 0, depth.shape[1]-1)
    z = float(depth[cy, cx])
    diam_px = (wbox + hbox) / 2.0
    diam_cm = diam_px * px_to_cm * (z / 1.0)
    diam_cm = max(0.5, min(diam_cm, 200.0))
    vol_cm3 = (math.pi/6.0) * (diam_cm ** 3)
    weight_g = vol_cm3 * density
    return {"diam_cm": diam_cm, "volume_cm3": vol_cm3, "weight_g": weight_g, "depth_m": z}


def synth_gps_imu_for_images(image_paths, center_lat=12.9716, center_lon=77.5946, spacing_m=5.0):
    meta = {}
    n = len(image_paths)
    cols = GRID_COLS
    rows = int(math.ceil(n / cols))
    m_to_deg = 1.0 / 111000.0
    start_x = - (cols-1)/2 * spacing_m
    start_y = - (rows-1)/2 * spacing_m
    for idx, p in enumerate(image_paths):
        gx = idx % cols
        gy = idx // cols
        off_x = start_x + gx * spacing_m
        off_y = start_y + gy * spacing_m
        lat = center_lat + off_y * m_to_deg
        lon = center_lon + off_x * m_to_deg / math.cos(center_lat * math.pi/180)
        imu = {"roll": round(random.uniform(-2,2),2), "pitch": round(random.uniform(-2,2),2), "yaw": round(random.uniform(-180,180),2)}
        meta[p] = {"gps": (lat, lon), "imu": imu}
    return meta

gps_meta = gps_imu_for_images(image_paths)
all_points = []
yield_report = {}
gps_coords = []
weights = []


side_by_side_images = []

for idx, img_path in enumerate(image_paths):
    bgr = cv2.imread(img_path)
    if bgr is None:
        print("Warning: failed to read:", img_path)
        continue
    img = cv2.resize(bgr, (640,640), interpolation=cv2.INTER_AREA)
    detections, mask = detect_fruits_mask(img)
    depth = synth_depth(img.shape, detections)

    
    det_estimates = [estimate_yield(d, depth) for d in detections]
    total_weight = sum([e["weight_g"] for e in det_estimates])

    gps, imu = gps_meta[img_path]["gps"], gps_meta[img_path]["imu"]
    basename = os.path.basename(img_path)
    yield_report[basename] = {
        "gps": gps,
        "imu": imu,
        "detections": len(detections),
        "est_weight_g": round(total_weight, 2)
    }

    gps_coords.append(gps)
    weights.append(total_weight)

    
    for e, d in zip(det_estimates, detections):
        cx, cy = d["centroid"]
        all_points.append((float(cx), float(e["depth_m"]),))

    
    if len(side_by_side_images) < VIS_SAMPLES:
        
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        depth_vis = (255 * (np.clip(depth, 0.0, 5.0) / 5.0)).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
        
        vis = img.copy()
        for d in detections:
            x,y,wbox,hbox = d["bbox"]
            cv2.rectangle(vis, (x,y), (x+wbox,y+hbox), (0,255,0), 2)
        combo = np.hstack([vis, mask_rgb, depth_vis])
        side_by_side_images.append((basename, combo))

os.makedirs("/content/outputs", exist_ok=True)
for i, (name, combo) in enumerate(side_by_side_images):
    fn = f"/content/outputs/vis_{i+1}_{name}"
    cv2.imwrite(fn, combo)
    print("Saved visual:", fn)
    if COLAB:
        try:
            files.download(fn)
        except Exception:
            pass
    plt.figure(figsize=(12,6))
    plt.imshow(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Sample {i+1}: original | mask | depth")
    plt.show()

pointcloud_png = "/content/pointcloud.png"
if len(all_points) > 0:
    pts = np.array(all_points)
    xs = pts[:,0]
    zs = pts[:,1]
    plt.figure(figsize=(8,6))
    sc = plt.scatter(xs, zs, c=zs, cmap="viridis", s=24, edgecolors="k")
    plt.colorbar(sc, label="Depth (m)")
    plt.xlabel("X (pixel)")
    plt.ylabel("Depth (m)")
    plt.title("Point Cloud X–Z view (fruit positions)")
    plt.gca().invert_yaxis()
    plt.savefig(pointcloud_png, bbox_inches='tight', dpi=150)
    plt.show()
    try_download(pointcloud_png)
else:
    print("No points detected to form a pointcloud.")


heatmap_png = "/content/orchard_heatmap.png"
if len(gps_coords) > 0:
    lats = [g[0] for g in gps_coords]
    lons = [g[1] for g in gps_coords]
    plt.figure(figsize=(8,6))
    sc = plt.scatter(lons, lats, c=weights, s=200, cmap="Reds", edgecolors="k")
    plt.colorbar(sc, label="Estimated Yield (g)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Orchard-scale Yield Heatmap (GPS)")
    plt.savefig(heatmap_png, bbox_inches='tight', dpi=150)
    plt.show()
    try_download(heatmap_png)
else:
    print("No GPS coordinates available for heatmap.")

cum_png = "/content/cumulative_yield.png"
if len(gps_coords) >= 2:

    def haversine_m(a,b):
        lat1,lon1 = a; lat2,lon2 = b
        R = 6371000.0
        phi1,phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)
        aa = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*(math.sin(dlambda/2)**2)
        return 2*R*math.atan2(math.sqrt(aa), math.sqrt(1-aa))
    distances = [0.0]
    for i in range(1, len(gps_coords)):
        distances.append(distances[-1] + haversine_m(gps_coords[i-1], gps_coords[i]))
    cumulative = np.cumsum(weights)
    plt.figure(figsize=(8,6))
    plt.plot(distances, cumulative, marker='o', linewidth=2, color='green')
    plt.xlabel("Distance traveled (m)")
    plt.ylabel("Cumulative Yield (g)")
    plt.title("Cumulative Yield Curve across Orchard Path")
    plt.grid(True)
    plt.savefig(cum_png, bbox_inches='tight', dpi=150)
    plt.show()
    try_download(cum_png)
else:
    print("Need at least 2 GPS points to compute cumulative distances.")

# -
report_path = "/content/yield_report.json"
with open(report_path, "w") as f:
    json.dump(yield_report, f, indent=2)
print("Saved report:", report_path)
try_download(report_path)

print("ALL DONE — outputs saved. Files: ")
for f in [pointcloud_png, heatmap_png, cum_png, report_path]:
    print("  ", f, "->", "exists" if os.path.exists(f) else "MISSING")
