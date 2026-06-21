from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os
import random
import numpy as np
import math
from fake_data import generate_person

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(BASE_DIR, "..", "data", "fonts")


def load_fonts():
    def tf(name, size):
        return ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    return {
        "r11": tf("LiberationSans-Regular.ttf", 11),
        "r12": tf("LiberationSans-Regular.ttf", 12),
        "r13": tf("LiberationSans-Regular.ttf", 13),
        "r14": tf("LiberationSans-Regular.ttf", 14),
        "r16": tf("LiberationSans-Regular.ttf", 16),
        "b11": tf("LiberationSans-Bold.ttf", 11),
        "b12": tf("LiberationSans-Bold.ttf", 12),
        "b13": tf("LiberationSans-Bold.ttf", 13),
        "b14": tf("LiberationSans-Bold.ttf", 14),
        "b16": tf("LiberationSans-Bold.ttf", 16),
        "b18": tf("LiberationSans-Bold.ttf", 18),
        "b20": tf("LiberationSans-Bold.ttf", 20),
        "b24": tf("LiberationSans-Bold.ttf", 24),
        "b28": tf("LiberationSans-Bold.ttf", 28),
        "d11": tf("NotoSansDevanagari-Regular.ttf", 11),
        "d12": tf("NotoSansDevanagari-Regular.ttf", 12),
        "d13": tf("NotoSansDevanagari-Regular.ttf", 13),
        "d14": tf("NotoSansDevanagari-Regular.ttf", 14),
        "d16": tf("NotoSansDevanagari-Regular.ttf", 16),
        "d18": tf("NotoSansDevanagari-Regular.ttf", 18),
        "db14": tf("NotoSansDevanagari-Bold.ttf", 14),
        "db16": tf("NotoSansDevanagari-Bold.ttf", 16),
        "db18": tf("NotoSansDevanagari-Bold.ttf", 18),
        "db20": tf("NotoSansDevanagari-Bold.ttf", 20),
        "db22": tf("NotoSansDevanagari-Bold.ttf", 22),
    }

def to_dev(n: str) -> str:
    return n.translate(str.maketrans("0123456789", "०१२३४५६७८९"))


# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────
def draw_emblem(draw, cx, cy, r=28, color="#8B0000"):
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline=color, width=2)
    draw.ellipse([cx-r+3, cy-r+3, cx+r-3, cy+r-3], outline=color, width=1)
    draw.arc([cx-9, cy-r+4, cx+9, cy-r+16], 200, 340, fill=color, width=2)
    for angle_deg in range(0, 360, 45):
        a = math.radians(angle_deg)
        x1 = cx + (r-12)*math.cos(a)
        y1 = cy + (r-12)*math.sin(a)
        x2 = cx + (r-5)*math.cos(a)
        y2 = cy + (r-5)*math.sin(a)
        draw.line([(x1,y1),(x2,y2)], fill=color, width=1)
    pts = [(cx-14,cy+8),(cx-5,cy-5),(cx+2,cy+5),(cx+2,cy+5),(cx+9,cy-6),(cx+16,cy+8)]
    draw.polygon([pts[0],pts[1],pts[2]], fill=color)
    draw.polygon([pts[3],pts[4],pts[5]], fill=color)
    draw.ellipse([cx-4, cy+4, cx+4, cy+10], fill=color)


def draw_emblem_watermark(img, cx, cy, r=110, color=(180,160,120), alpha=40):
    overlay = Image.new("RGBA", img.size, (0,0,0,0))
    d = ImageDraw.Draw(overlay)
    wc = color + (alpha,)
    d.ellipse([cx-r, cy-r, cx+r, cy+r], outline=wc, width=4)
    d.ellipse([cx-r+8, cy-r+8, cx+r-8, cy+r-8], outline=wc, width=2)
    for angle_deg in range(0, 360, 30):
        a = math.radians(angle_deg)
        x1 = cx + (r-20)*math.cos(a)
        y1 = cy + (r-20)*math.sin(a)
        x2 = cx + (r-6)*math.cos(a)
        y2 = cy + (r-6)*math.sin(a)
        d.line([(x1,y1),(x2,y2)], fill=wc, width=2)
    pts = [(cx-40,cy+20),(cx-12,cy-20),(cx+5,cy+10),
           (cx+5,cy+10),(cx+22,cy-22),(cx+44,cy+20)]
    d.polygon([pts[0],pts[1],pts[2]], fill=wc)
    d.polygon([pts[3],pts[4],pts[5]], fill=wc)
    base = img.convert("RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def stamp_circle(draw, cx, cy, r=44, texts=None, color="#4A35AA"):
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline=color, width=3)
    draw.ellipse([cx-r+5, cy-r+5, cx+r-5, cy+r-5], outline=color, width=1)
    if texts:
        fd = ImageFont.truetype(os.path.join(FONT_DIR,"NotoSansDevanagari-Regular.ttf"),10)
        fl = ImageFont.truetype(os.path.join(FONT_DIR,"LiberationSans-Regular.ttf"),9)
        total = len(texts)
        for i,(txt,is_dev) in enumerate(texts):
            yoff = cy - (total-1)*7 + i*14
            draw.text((cx,yoff), txt, font=(fd if is_dev else fl),
                      fill=color, anchor="mm")


def fingerprint_box(draw, bx, by, bw, bh, color="#6868B0"):
    draw.rectangle([bx,by,bx+bw,by+bh], outline="#000000", width=1)
    cx, cy = bx+bw//2, by+bh//2-4
    for i in range(5, min(bw,bh)//2 - 2, 5):
        ox, oy = random.randint(-2,2), random.randint(-2,2)
        draw.ellipse([cx-i+ox, cy-int(i*0.72)+oy,
                      cx+i+ox, cy+int(i*0.72)+oy],
                     outline=color, width=1)
    draw.ellipse([cx-3,cy-3,cx+3,cy+3], fill=color)


def signature_scribble(draw, x, y, w=90, h=26, color="#CC0000", seed=None):
    if seed: random.seed(seed)
    pts = [(x, y+h//2)]
    step = w // 9
    for i in range(1,10):
        pts.append((x + i*step, y + random.randint(3, h-3)))
    for i in range(len(pts)-1):
        draw.line([pts[i], pts[i+1]], fill=color, width=2)
        if random.random() > 0.65:
            mx = (pts[i][0]+pts[i+1][0])//2
            my = (pts[i][1]+pts[i+1][1])//2
            draw.arc([mx-5,my-5,mx+5,my+5], 0, 280, fill=color, width=2)


def scan_effect(img: Image.Image) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    arr += np.random.normal(0, 4, arr.shape)
    h, w = arr.shape[:2]
    Y,X = np.ogrid[:h,:w]
    dist = np.sqrt(((X-w/2)/(w/2))**2 + ((Y-h/2)/(h/2))**2)
    arr *= (1 - 0.10*dist)[:,:,np.newaxis]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    return out.filter(ImageFilter.GaussianBlur(0.35))


# ─────────────────────────────────────────────
# CITIZENSHIP FRONT
# ─────────────────────────────────────────────
def build_citizenship_front(person: dict) -> Image.Image:
    W, H = 720, 510
    img = Image.new("RGB", (W,H), "#F6EFC8")
    draw = ImageDraw.Draw(img)
    f = load_fonts()

    for x in range(0,W,14): draw.line([(x,0),(x,H)], fill="#EDE4A6", width=1)
    for y in range(0,H,14): draw.line([(0,y),(W,y)], fill="#EDE4A6", width=1)

    draw.rectangle([3,3,W-3,H-3], outline="#7A6010", width=2)
    draw.rectangle([8,8,W-8,H-8], outline="#A08828", width=1)

    draw_emblem(draw, 52, 54, r=32, color="#8B0000")

    stamp_circle(draw, W-60, 60, r=56,
                 texts=[("जिल्ला प्रशासन",True),
                        ("कार्यालय",True),
                        (person["issued_district"],False)],
                 color="#3D2A90")
    stamp_circle(draw, W-22, 128, r=28,
                 texts=[("नेपाल सरकार",True)], color="#2E2080")

    draw.text((W//2, 8),  "नेपाल सरकार",  font=f["db22"], fill="#111", anchor="mt")
    draw.text((W//2, 36), "गृह मन्त्रालय", font=f["db18"], fill="#111", anchor="mt")
    draw.text((W//2, 60),
              f"जिल्ला प्रशासन कार्यालय, {person['issued_district']}",
              font=f["db16"], fill="#CC0000", anchor="mt")

    draw.line([(18,88),(W-18,88)],   fill="#7A6010", width=1)
    draw.text((W//2,92), "नेपाली नागरिकताको प्रमाणपत्र",
              font=f["db20"], fill="#111", anchor="mt")
    draw.line([(18,122),(W-18,122)], fill="#7A6010", width=2)

    cn = person["citizenship_no"]
    draw.text((18,126), f"ना.प्र.नं: {to_dev(cn[:7])}",
              font=f["d12"], fill="#222")
    draw.text((18,142), to_dev(cn.split('-')[-1]),
              font=f["db16"], fill="#111")

    PX,PY,PW,PH = 18,158,118,152
    draw.rectangle([PX,PY,PX+PW,PY+PH], outline="#555", width=2, fill="#C8BFA0")
    draw.text((PX+PW//2, PY+PH//2), "फोटो", font=f["d14"], fill="#777", anchor="mm")

    FX, VX, RX, ROW = 146, 320, W-16, 28
    y = 158

    dob = person["dob"].split("/")
    dob_str = f"साल {to_dev(dob[2])}  महिना {to_dev(dob[1])}  गते {to_dev(dob[0])}"

    rows = [
        ("नाम, थर",           person["full_name"],                                    True),
        ("जन्मस्थान",          person["district"],                                     True),
        ("स्थायी बासस्थान",    f"जिल्ला {person['district']}",                        True),
        ("गा.वि.स./उ.म.न.पा.", person["address"],                                     True),
        ("जन्ममिति",           dob_str,                                                True),
        ("बाबुको नामथर",       f"{random.choice(['Ram','Hari','Shyam'])} {person['full_name'].split()[-1]}", True),
        ("देगाना",             "नागरिकता",                                             False),
        ("आमाको नामथर",       "—",                                                    False),
        ("पत्नी/पतिको नामथर", "—",                                                    False),
        ("ठेगाना",             person["address"],                                      False),
    ]

    for label, value, show_right in rows:
        draw.text((FX, y+3), label+" :", font=f["d12"], fill="#333")
        draw.text((VX, y+3), value,      font=f["d13"], fill="#111")
        if show_right:
            draw.text((RX, y+3), "नागरिकता", font=f["d11"], fill="#444", anchor="ra")
        draw.line([(FX, y+ROW),(W-16, y+ROW)], fill="#B0A060", width=1)
        y += ROW

    SY = PY+PH+10
    signature_scribble(draw, PX, SY, w=100, h=22, color="#CC0000",
                       seed=hash(person["full_name"]))
    draw.text((PX, SY+26), person["full_name"].split()[0][:6]+" राई",
              font=f["db14"], fill="#CC0000")
    draw.text((PX, SY+42), "शाखा अधिकृत", font=f["db14"], fill="#CC0000")

    draw.line([(16,H-24),(W-16,H-24)], fill="#7A6010", width=1)
    draw.text((W//2,H-14), "यो प्रमाणपत्र अरुलाई हस्तान्तरण गर्न पाइँदैन।",
              font=f["d11"], fill="#555", anchor="mm")

    return scan_effect(img)


# ─────────────────────────────────────────────
# CITIZENSHIP BACK
# ─────────────────────────────────────────────
def build_citizenship_back(person: dict) -> Image.Image:
    W, H = 720, 510
    img = Image.new("RGB", (W,H), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    f = load_fonts()

    draw.rectangle([10,8,W-10,H-8],   outline="#000", width=2)
    draw.rectangle([13,11,W-13,H-11], outline="#000", width=1)

    draw.text((W//2,16),
        "Government of Nepal has issued this Citizenship Certificate with following details:",
        font=f["b12"], fill="#000", anchor="mt")
    draw.line([(14,36),(W-14,36)], fill="#000", width=1)

    y = 42
    draw.text((20,y), "Citizenship Certificate No.", font=f["b13"], fill="#000")
    draw.text((238,y),
        f"0{cn.split('-')[0]}/{cn.split('-')[1]}  —  {cn.split('-')[-1]}"
        if (cn := person["citizenship_no"]) else "",
        font=f["b13"], fill="#CC0000")
    draw.line([(14,y+20),(W-14,y+20)], fill="#000", width=1)
    y += 26

    dob = person["dob"].split("/")
    sex = random.choice(["M.","F."])

    def eng_row(label, value, extra=None):
        nonlocal y
        draw.text((20,y),  label, font=f["b12"], fill="#000")
        draw.text((215,y), value, font=f["r13"], fill="#000")
        if extra:
            draw.text((W-115,y), extra, font=f["b12"], fill="#000")
        draw.line([(14,y+22),(W-14,y+22)], fill="#999", width=1)
        y += 26

    eng_row("Full Name (in block):",       person["full_name"].upper(), extra=f"Sex: {sex}")
    eng_row("Date of Birth (AD):",         f"Year {dob[2]}    Month {dob[1]}    Day {dob[0]}")
    eng_row("Birth Place (in block):",     person["district"].upper())
    eng_row("Permanent Address (in block):", f"District  {person['district'].upper()}")

    ward = random.randint(1,32)
    draw.text((20,y),    "VDC/Municipality/Sub/Metropolis", font=f["b12"], fill="#000")
    draw.text((265,y),   person["address"],   font=f["r12"], fill="#000")
    draw.text((W-110,y), f"Ward No. {ward:02d}", font=f["b12"], fill="#000")
    draw.line([(14,y+20),(W-14,y+20)], fill="#000", width=2)
    y += 26

    draw.text((20,y),
        "नेपाल नागरिकता ऐन, २०६३ बमोजिम यो नागरिकताको प्रमाणपत्र दिइएको छ।",
        font=f["d12"], fill="#000")
    y += 20
    draw.text((20,y),    "प्रमाणपत्र पाउनेको दस्तखत :", font=f["d12"], fill="#000")
    draw.text((W//2,y),  "नागरिकताको किसिम: वंशज",     font=f["d12"], fill="#000")
    y += 18
    draw.line([(14,y),(W-14,y)], fill="#000", width=1)
    y += 8

    draw.text((20,y), "औंठाको छाप", font=f["d12"], fill="#000")
    y += 18
    fp_y = y
    for i,lbl in enumerate(["(दायाँ)","(बायाँ)"]):
        bx = 20 + i*118
        fingerprint_box(draw, bx, fp_y, 105, 92, color="#6868B0")
        draw.text((bx+52, fp_y+96), lbl, font=f["d11"], fill="#000", anchor="mt")

    rx, ry = 268, fp_y
    draw.text((rx,ry), "प्रमाणपत्र दिने अधिकारीको", font=f["d12"], fill="#000")
    ry += 18
    draw.text((rx,ry), "दस्तखत", font=f["d12"], fill="#000")
    draw.line([(rx+58,ry+10),(W-18,ry+10)], fill="#000", width=1)
    ry += 24
    signature_scribble(draw, rx, ry, w=130, h=28, color="#CC0000",
                       seed=hash(person["citizenship_no"]))
    ry += 36
    draw.text((rx,ry), "नाम थर :", font=f["d12"], fill="#CC0000")
    signature_scribble(draw, rx+70, ry, w=100, h=16, color="#CC0000",
                       seed=hash(person["full_name"])^42)
    ry += 22
    draw.text((rx,ry), "दर्जा :",  font=f["d12"], fill="#CC0000")
    ry += 22
    draw.text((rx,ry), f"मिति : {to_dev(person['issued_date'])}",
              font=f["db14"], fill="#CC0000")

    stamp_circle(draw, W-72, H-62, r=48,
                 texts=[("जिल्ला प्रशासन",True),(person["issued_district"],False)],
                 color="#CC0000")

    draw.line([(14,H-24),(W-14,H-24)], fill="#000", width=1)
    draw.text((W//2,H-14),
        "यो प्रमाणपत्र कसैले फेला पाएमा नजिकको जिल्ला प्रशासन कार्यालयमा बुझाइदिनुहोला।",
        font=f["d11"], fill="#333", anchor="mm")

    return img


# ─────────────────────────────────────────────
# PAN CARD — LANDSCAPE
# ─────────────────────────────────────────────
def build_pan_card(person: dict) -> Image.Image:
    W, H = 760, 478
    img = Image.new("RGB", (W,H), "#FAFAF8")
    draw = ImageDraw.Draw(img)
    f = load_fonts()

    for i in range(-H, W+H, 18):
        draw.line([(i,0),(i+H,H)], fill="#F0EEE8", width=1)

    img  = draw_emblem_watermark(img, W//2+30, H//2+20, r=130, color=(160,130,90), alpha=35)
    draw = ImageDraw.Draw(img)

    draw.rectangle([4,4,W-4,H-4], outline="#BBBBBB", width=2)
    draw_emblem(draw, 52, 44, r=34, color="#8B0000")

    draw.text((W//2, 10), "Government of Nepal",      font=f["b18"], fill="#CC0000", anchor="mt")
    draw.text((W//2, 36), "Inland Revenue Department", font=f["b14"], fill="#CC0000", anchor="mt")

    PW, PH = 88, 102
    PX, PY = W-PW-14, 8
    draw.rectangle([PX,PY,PX+PW,PY+PH], outline="#888", width=1, fill="#DDDDDD")
    hcx, hcy = PX+PW//2, PY+28
    draw.ellipse([hcx-16,hcy-16,hcx+16,hcy+16], fill="#AAAAAA")
    draw.ellipse([hcx-24,hcy+18,hcx+24,hcy+50], fill="#AAAAAA")

    BY = 68
    draw.rectangle([0,BY,W,BY+42], fill="#1565C0")
    draw.text((W//2, BY+21), "Permanent Account Number Card",
              font=f["b18"], fill="#FFFFFF", anchor="mm")

    LX, LVX, y, ROW = 18, 115, BY+56, 38

    def pan_field(label, value):
        nonlocal y
        draw.text((LX,y),  label+":", font=f["b13"], fill="#222")
        draw.text((LVX,y), value,     font=f["r14"], fill="#111")
        draw.line([(LX, y+ROW-4),(W//2+40, y+ROW-4)], fill="#DDDDDD", width=1)
        y += ROW

    pan_field("PAN.",          person["pan_no"])
    pan_field("Name",          person["full_name"])
    pan_field("Address",       person["address"])
    pan_field("Father's Name",
              f"{random.choice(['Ram Prasad','Hari Bahadur','Shyam Lal'])} "
              f"{person['full_name'].split()[-1]}")
    pan_field("Date of Birth", person["dob"])
    pan_field("ID No.",        str(random.randint(40,99)))

    draw.text((LX,y), "Signature:", font=f["b13"], fill="#222")
    signature_scribble(draw, LVX, y, w=120, h=24, color="#CC0000",
                       seed=hash(person["pan_no"]))

    RX, RY, RL = W//2+60, PY+PH+14, 95

    def right_field(label, value, ypos):
        draw.text((RX,ypos),    label+":", font=f["b13"], fill="#222")
        draw.text((RX+RL,ypos), value,     font=f["r13"], fill="#111")
        draw.line([(RX,ypos+ROW-4),(W-14,ypos+ROW-4)], fill="#DDDDDD", width=1)
        return ypos + ROW

    ry = RY
    ry = right_field("Officer",      f"{random.choice(['Ranjita','Sunita','Kamala'])} Dutta", ry)
    ry = right_field("Date",         person["issued_date"], ry)
    ry = right_field("Organization", "Inland Revenue Dept", ry)

    draw.line([(14,H-22),(W-14,H-22)], fill="#CCCCCC", width=1)
    draw.text((W//2, H-13),
        '"Our tax is for our own development and for a prosperous Nepal."',
        font=f["r11"], fill="#CC0000", anchor="mm")

    return scan_effect(img)


# ─────────────────────────────────────────────
# DRIVING LICENSE — LANDSCAPE
# ─────────────────────────────────────────────
def build_driving_license(person: dict) -> Image.Image:
    W, H = 780, 490
    f = load_fonts()

    img  = Image.new("RGB", (W,H), "#C8E6C9")
    draw = ImageDraw.Draw(img)

    for row in range(H):
        g = int(185 + 38*math.sin(row*0.022))
        r = int(155 + 22*math.cos(row*0.016))
        b = int(162 + 18*math.sin(row*0.028+1))
        draw.line([(0,row),(W,row)], fill=(r,g,b))

    for i in range(0,W+H,14):
        draw.line([(i,0),(max(0,i-H),H)], fill=(255,255,255), width=1)

    img  = draw_emblem_watermark(img, W//2-10, H//2+15, r=110, color=(30,90,30), alpha=28)
    draw = ImageDraw.Draw(img)

    draw.rectangle([3,3,W-3,H-3], outline="#1B5E20", width=3)
    draw.rectangle([7,7,W-7,H-7], outline="#388E3C", width=1)

    draw.text((W//2,10), "GOVERNMENT OF NEPAL", font=f["b24"], fill="#CC0000", anchor="mt")
    draw.text((W//2,40), "DRIVING LICENSE",     font=f["b20"], fill="#CC0000", anchor="mt")
    draw.line([(18,66),(W-18,66)], fill="#1B5E20", width=2)

    fx, fy = W-62, 8
    draw.polygon([(fx,fy),(fx+44,fy),(fx+44,fy+28),(fx,fy+50)], fill="#003893")
    draw.polygon([(fx,fy),(fx+36,fy),(fx+36,fy+22),(fx,fy+40)], fill="#CC0000")
    draw.ellipse([fx+14,fy+18,fx+22,fy+26], fill="#FFFFFF")

    CX,CY,CW,CH = 18,96,68,52
    draw.rectangle([CX,CY,CX+CW,CY+CH], fill="#D4AF37", outline="#9A7010", width=2)
    for ci in range(3):
        for cj in range(2):
            draw.rectangle([CX+6+ci*20, CY+6+cj*20, CX+20+ci*20, CY+18+cj*20],
                           fill="#B8960C", outline="#8B6914", width=1)

    LX, Ly = 18, 72
    draw.text((LX,Ly),    f"D.L.No.: {person['license_no']}", font=f["b12"], fill="#000")
    draw.text((LX,Ly+20), f"B.G.:  {random.choice(['A+','B+','AB+','O+'])}", font=f["b12"], fill="#000")
    draw.text((LX,Ly+80), f"D.O.I.:  {person['issued_date']}", font=f["b12"], fill="#000")
    draw.text((LX,Ly+102),f"D.O.E.:  {person['dob']}",        font=f["b12"], fill="#000")

    RX, RY, LBW = 205, 74, 135

    def lic_row(label, value, ypos):
        draw.text((RX,     ypos), f"{label}:", font=f["b12"], fill="#1A1A1A")
        draw.text((RX+LBW, ypos), value,       font=f["r12"], fill="#000")
        return ypos + 24

    RY = lic_row("Name",           person["full_name"],       RY)
    RY = lic_row("Address",        f"{person['address']},",   RY)
    draw.text((RX+LBW, RY), "Nepal", font=f["r12"], fill="#000")
    RY += 20
    RY = lic_row("License Office", person["issued_district"], RY)
    RY = lic_row("D.O.B.",         person["dob"],             RY)
    RY = lic_row("F/H Name",
                 f"{random.choice(['Bhakta','Ram','Hari'])} Bahadur "
                 f"{person['full_name'].split()[-1]}", RY)
    RY = lic_row("Citizenship No.", person["citizenship_no"], RY)
    RY = lic_row("Passport No.",    "",                       RY)
    RY = lic_row("Phone No.",       f"98{random.randint(10000000,99999999)}", RY)

    draw.text((W-118, 192), "Category:", font=f["b12"], fill="#000")
    draw.text((W-60,  192), "A",         font=f["b16"], fill="#000")

    PHW, PHH = 105, 118
    PHX, PHY = W-PHW-12, 72
    draw.rectangle([PHX,PHY,PHX+PHW,PHY+PHH], fill="#E0E0E0", outline="#CC0000", width=2)
    draw.text((PHX+PHW//2, PHY+PHH//2), "Photo", font=f["r12"], fill="#888", anchor="mm")

    draw.line([(14,H-90),(W-14,H-90)], fill="#1B5E20", width=2)
    SBY = H-86

    draw.rectangle([18,SBY,225,H-12], outline="#1B5E20", width=1, fill="#FAFAFA")
    draw.text((120, SBY+6), "Issued By", font=f["b12"], fill="#000", anchor="mt")
    signature_scribble(draw, 28, SBY+28, w=110, h=22, color="#000",
                       seed=hash(person["license_no"]))

    MCX, MCY = W//2, H-48
    draw.ellipse([MCX-30,MCY-14,MCX+30,MCY+14], fill="#8B6914")
    draw.ellipse([MCX-18,MCY-20,MCX+18,MCY-8],  fill="#8B6914")

    draw.rectangle([W-228,SBY,W-16,H-12], outline="#1B5E20", width=1, fill="#FAFAFA")
    draw.text((W-122, SBY+6), "Signature of Holder", font=f["b12"], fill="#000", anchor="mt")
    signature_scribble(draw, W-215, SBY+28, w=115, h=22, color="#000",
                       seed=hash(person["full_name"])^99)

    return scan_effect(img)


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────
def build_citizenship_card(person: dict) -> Image.Image:
    front = build_citizenship_front(person)
    back  = build_citizenship_back(person)
    out   = Image.new("RGB", (720, 510*2+12), "#777777")
    out.paste(front, (0,0))
    out.paste(back,  (0,522))
    return out

#(build_citizenship_card(generate_person())).show()
#(build_driving_license(generate_person())).show()
#(build_pan_card(generate_person())).show()
